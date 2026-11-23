"""Reproducible BC / DAgger / GAIL comparison using imitation's implementations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv
from imitation.algorithms import bc
from imitation.algorithms.dagger import SimpleDAggerTrainer, LinearBetaSchedule
from imitation.algorithms.adversarial.gail import GAIL
from imitation.data.types import TrajectoryWithRew
from imitation.rewards.reward_nets import BasicRewardNet
from imitation.util import logger
from imitation.util.networks import RunningNorm

from lane_env import LaneKeepingEnv


class OraclePolicy(BasePolicy):
    def __init__(self, env):
        super().__init__(env.observation_space, env.action_space)
        self.env = env

    def _predict(self, observation, deterministic=False):
        if observation.shape[0] != 1:
            raise ValueError("MetaDrive's process-global engine requires one environment per process")
        return torch.as_tensor(self.env.expert_action()[None], device=observation.device)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))


def collect_demonstrations(cfg, folder, teacher):
    folder.mkdir(parents=True, exist_ok=True)
    trajectories = []
    metadata = []
    env = LaneKeepingEnv(cfg["horizon"], teacher=teacher)
    try:
        for i in range(max(cfg["budgets"])):
            obs, info = env.reset(seed=i, options={"map_seed": i, "branch": i % 2})
            observations, actions, rewards, infos = [obs.copy()], [], [], []
            for _ in range(cfg["horizon"]):
                action = env.expert_action()
                obs, rew, terminated, truncated, info = env.step(action)
                observations.append(obs.copy())
                actions.append(action.copy())
                rewards.append(rew)
                infos.append(info)
            if info["failed"] or not info["arrived"]:
                raise RuntimeError(f"Expert failed map {i}: {info}; fix expert before comparing learners")
            trajectory = TrajectoryWithRew(
                obs=np.array(observations), acts=np.array(actions),
                infos=np.array(infos, dtype=object), terminal=False,
                rews=np.array(rewards, dtype=np.float32),
            )
            trajectories.append(trajectory)
            np.savez_compressed(folder / f"episode_{i:03d}.npz", obs=trajectory.obs,
                                acts=trajectory.acts, rews=trajectory.rews,
                                lateral_m=[x["lateral_m"] for x in infos],
                                active=[x["active"] for x in infos])
            metadata.append(dict(episode=i, map_seed=i, branch=i % 2,
                                 steps=len(actions), source="ppo_expert",
                                 failed=info["failed"], arrived=info["arrived"]))
            print(f"Expert episode {i + 1}/{max(cfg['budgets'])} passed", flush=True)
    finally:
        env.close()
    write_json(folder / "metadata.json", metadata)
    return trajectories


def fit(algorithm, demonstrations, env, cfg, seed, device, folder):
    set_random_seed(seed)
    rng = np.random.default_rng(seed)
    venv = DummyVecEnv([lambda: env])
    venv.seed(seed)
    log = logger.configure(str(folder / "training"), ["csv"])
    started = time.monotonic()
    trainer = None
    if algorithm in ("bc", "dagger"):
        policy = ActorCriticPolicy(env.observation_space, env.action_space,
                                  lr_schedule=lambda _: 3e-4, net_arch=[64, 64],
                                  log_std_init=-2.0).to(device)
        trainer = bc.BC(observation_space=env.observation_space, action_space=env.action_space,
                        policy=policy, demonstrations=demonstrations, rng=rng,
                        batch_size=64, ent_weight=0., device=device, custom_logger=log)
        trainer.train(n_epochs=cfg["bc_epochs"], progress_bar=False)
        if algorithm == "dagger":
            trainer = SimpleDAggerTrainer(
                venv=venv, scratch_dir=folder / "dagger", expert_policy=OraclePolicy(env),
                bc_trainer=trainer, expert_trajs=demonstrations, rng=rng,
                beta_schedule=LinearBetaSchedule(4), custom_logger=log,
            )
            trainer.train(total_timesteps=cfg["dagger_steps"],
                          rollout_round_min_episodes=1,
                          rollout_round_min_timesteps=cfg["dagger_round_steps"],
                          bc_train_kwargs=dict(n_epochs=cfg["dagger_epochs"], progress_bar=False,
                                               log_rollouts_venv=None))
            policy = trainer.policy
        policy.save(folder / "policy.pt")
    else:
        learner = PPO("MlpPolicy", venv, n_steps=cfg["ppo_steps"], batch_size=64,
                      learning_rate=3e-4, n_epochs=5, ent_coef=0., seed=seed,
                      policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.), device=device)
        reward = BasicRewardNet(env.observation_space, env.action_space,
                                use_next_state=False, use_done=False,
                                normalize_input_layer=RunningNorm, hid_sizes=(64, 64))
        trainer = GAIL(demonstrations=demonstrations, demo_batch_size=64,
                       gen_replay_buffer_capacity=cfg["ppo_steps"] * 4,
                       n_disc_updates_per_round=4, venv=venv, gen_algo=learner,
                       reward_net=reward, custom_logger=log,
                       allow_variable_horizon=False)
        trainer.train(total_timesteps=cfg["gail_steps"])
        learner.save(folder / "policy.zip")
        torch.save(reward.state_dict(), folder / "reward_net.pt")
        policy = learner.policy
    stats = dict(training_seconds=time.monotonic() - started,
                 initial_demonstration_episodes=len(demonstrations),
                 initial_training_transitions=sum(len(t.acts) for t in demonstrations),
                 initial_label_count=sum(int((t.obs[:-1, -1] == 0).sum()) for t in demonstrations),
                 additional_expert_queries=env.expert_queries,
                 environment_steps=env.total_env_steps,
                 source="ppo_expert", device=str(device))
    write_json(folder / "training_stats.json", stats)
    return policy, venv, stats


def evaluate(policy, env, demonstrations, cfg, folder):
    # Compare only physical states before absorption.
    expert_obs = np.concatenate([t.obs[:-1][t.obs[:-1, -1] == 0] for t in demonstrations])
    # Units: metres, radians, m/s; scales define interpretable coverage distance.
    state_scale = np.array([2 / 0.25, np.pi / 0.10, 10 / 2.0])
    expert_states = expert_obs[:, :3] * state_scale
    tree = cKDTree(expert_states)
    rows, traces = [], []
    for map_seed in cfg["eval_maps"]:
        for offset in cfg["offsets"]:
            for branch in (0, 1):
                # Heading points outward, coupled to signed lateral offset.
                heading = -np.sign(offset) * cfg["eval_heading"]
                obs, info = env.reset(seed=map_seed, options=dict(
                    map_seed=map_seed, branch=branch, offset=offset, heading=heading))
                if map_seed == cfg["eval_maps"][0] and not (folder / "map_geometry.json").exists():
                    write_json(folder / "map_geometry.json", env.map_geometry())
                lat, states, records, speeds = [], [], [], []
                stable, recovery_step = 0, None
                for step in range(cfg["horizon"]):
                    active_before = not env.absorbed
                    action = env.expert_action() if policy is None else policy.predict(obs, deterministic=True)[0]
                    state_before = obs[:3].copy()
                    obs, _, _, _, info = env.step(action)
                    if active_before:
                        states.append(state_before)
                        lat.append(info["lateral_m"])
                        speeds.append(info["speed_mps"])
                        centered = (abs(info["lateral_m"]) < 0.25 and
                                    abs(info["heading_rad"]) < 0.05 and
                                    info["speed_mps"] > 2.5 and not info["failed"])
                        stable = stable + 1 if centered else 0
                        if stable >= cfg["recovery_steps"] and recovery_step is None:
                            recovery_step = step + 1
                    records.append(dict(step=step + 1, lateral_m=info["lateral_m"],
                                        heading_rad=info["heading_rad"], active=active_before,
                                        failed=info["failed"], steer=float(action[0]), x=info["x"], y=info["y"]))
                visited = np.array(states)
                distance = tree.query(visited * state_scale)[0]
                row = dict(map_seed=map_seed, branch=branch, offset=offset,
                           condition="centered" if offset == 0 else "off_center",
                           success=int(info["arrived"] and not info["failed"]),
                           failed=int(info["failed"]), wrong_branch=int(info["wrong_branch"]),
                           reached_branch=int(info["actual_branch"] is not None),
                           lateral_mae=float(np.abs(lat).mean()), max_lateral=float(np.abs(lat).max()),
                           speed_mps=float(np.mean(speeds)),
                           route_completion=info["route_completion"],
                           recovery_success=int(recovery_step is not None and
                                                recovery_step <= cfg["recovery_deadline"]),
                           recovery_seconds=None if recovery_step is None else recovery_step * .1,
                           state_ood_fraction=float((distance > 1.).mean()),
                           lateral_wasserstein_m=float(wasserstein_distance(
                               expert_obs[:, 0] * 2, visited[:, 0] * 2)),
                           failure_step=info["failure_step"], active_steps=len(lat))
                rows.append(row)
                for record in records:
                    record.update(map_seed=map_seed, branch=branch, offset=offset)
                    traces.append(record)
    pd.DataFrame(rows).to_csv(folder / "evaluation.csv", index=False)
    pd.DataFrame(traces).to_csv(folder / "traces.csv", index=False)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--out", default="runs/baseline")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--algorithms", nargs="+", default=["bc", "dagger", "gail"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expert", default="runs/ppo_expert/expert.zip")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: run with GPU sandbox access, or explicitly pass --device cpu")
    cfg = yaml.safe_load(Path(args.config).read_text())
    expert_path = Path(args.expert)
    validation_path = expert_path.parent / "validation.json"
    validation = json.loads(validation_path.read_text())
    if not validation.get("quality_gate_passed"):
        raise ValueError("PPO teacher has not passed its independent validation quality gate")
    teacher = PPO.load(expert_path, device=args.device).policy
    if set(range(max(cfg["budgets"]))) & set(cfg["eval_maps"]):
        raise ValueError("Training and evaluation map seeds must be disjoint")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        previous = json.loads((out / "manifest.json").read_text())
        if previous["config"] != cfg:
            raise ValueError("Output folder contains a different configuration; choose another --out")
        if previous["expert_sha256"] != hashlib.sha256(expert_path.read_bytes()).hexdigest():
            raise ValueError("Output folder used another PPO expert; choose another --out")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    manifest = dict(config=cfg, device=args.device, torch=torch.__version__,
                    cuda=torch.version.cuda, source="ppo_expert_baseline",
                    expert=str(expert_path), expert_sha256=hashlib.sha256(expert_path.read_bytes()).hexdigest(),
                    expert_validation=validation,
                    metadrive_commit=subprocess.check_output(
                        ["git", "-C", "vendor/metadrive", "rev-parse", "HEAD"], text=True).strip(),
                    algorithms=args.algorithms)
    manifest["code_sha256"] = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in ("lane_env.py", "y_fork.py", "experiment.py", "plot_results.py", "train_expert.py")}
    write_json(out / "manifest.json", manifest)
    demonstrations = collect_demonstrations(cfg, out / "demonstrations", teacher)
    all_rows = []
    expert_env = LaneKeepingEnv(cfg["horizon"], teacher=teacher)
    expert_dir = out / "expert"
    expert_dir.mkdir(exist_ok=True)
    try:
        expert_rows = evaluate(None, expert_env, demonstrations, cfg, expert_dir)
    finally:
        expert_env.close()
    for row in expert_rows:
        row.update(algorithm="expert", budget=max(cfg["budgets"]), seed=-1)
    all_rows.extend(expert_rows)
    for seed in cfg["seeds"]:
        for budget in cfg["budgets"]:
            selected = demonstrations[:budget]  # nested identical subsets for all methods
            for algorithm in args.algorithms:
                folder = out / f"{algorithm}_n{budget}_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                if args.resume and (folder / "evaluation.csv").exists():
                    rows = pd.read_csv(folder / "evaluation.csv").to_dict("records")
                    stats = json.loads((folder / "training_stats.json").read_text())
                    for row in rows:
                        row.update(algorithm=algorithm, budget=budget, seed=seed,
                                   additional_expert_queries=stats["additional_expert_queries"])
                    all_rows.extend(rows)
                    print(f"RESUME {algorithm} demos={budget} seed={seed}", flush=True)
                    continue
                print(f"START {algorithm} demos={budget} seed={seed}", flush=True)
                env = LaneKeepingEnv(cfg["horizon"], teacher=teacher)
                try:
                    policy, venv, stats = fit(algorithm, selected, env, cfg, seed, args.device, folder)
                    rows = evaluate(policy, env, selected, cfg, folder)
                    for row in rows:
                        row.update(algorithm=algorithm, budget=budget, seed=seed,
                                   additional_expert_queries=stats["additional_expert_queries"])
                    all_rows.extend(rows)
                    pd.DataFrame(all_rows).to_csv(out / "results.csv", index=False)
                finally:
                    env.close()
                print(f"DONE {algorithm} demos={budget} seed={seed}", flush=True)
    pd.DataFrame(all_rows).to_csv(out / "results.csv", index=False)
    subprocess.run([os.sys.executable, "plot_results.py", "--run", str(out)], check=True)


if __name__ == "__main__":
    main()
