"""imitation DAgger with valid labels, plus matched-label/curriculum clean BC."""
import argparse
import dataclasses
import fcntl
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from imitation.algorithms.bc import BC
from imitation.algorithms.dagger import SimpleDAggerTrainer, LinearBetaSchedule
from imitation.data import rollout
from imitation.data.types import TrajectoryWithRew
from imitation.util import logger
from experiment import OraclePolicy
from flow_study.environment import StudyEnv
from flow_study.data import load_episodes, windows
from flow_study.models import ActionPolicy, supervised_loader
from flow_study.evaluation import evaluate


class ValidDAgger(SimpleDAggerTrainer):
    def _load_all_demos(self):
        transitions, counts = super()._load_all_demos()
        mask = transitions.obs[:, -1] == 0
        arrays = {field.name: getattr(transitions, field.name)[mask]
                  for field in dataclasses.fields(transitions)}
        # imitation's HuggingFace serializer restores float arrays as float64.
        # Keep the simulator/policy's original float32 observation/action contract.
        for key in ('obs', 'next_obs', 'acts'):
            arrays[key] = arrays[key].astype(np.float32)
        valid = type(transitions)(**arrays)
        self.valid_transitions = valid
        return valid, counts


def bc_trainer(policy, x, y, seed, folder):
    return BC(observation_space=policy.observation_space, action_space=policy.action_space, policy=policy,
              demonstrations=supervised_loader(x, y), rng=np.random.default_rng(seed), batch_size=128,
              ent_weight=0., optimizer_kwargs=dict(lr=3e-4), device="cuda",
              custom_logger=logger.configure(str(folder / "training"), ["csv"]))


def train_budget(root, cfg, budget, seed):
    folder = root / "dagger" / f"n{budget}_seed{seed}"
    if (folder / "complete.json").exists():
        return
    if folder.exists():
        folder.rename(folder.with_name(folder.name + f"_incomplete_{time.time_ns()}"))
    folder.mkdir(parents=True)
    teacher = PPO.load("runs/ppo_expert/expert.zip", device="cpu").policy
    episodes = load_episodes(root, "goal", budget)
    x, y = windows(episodes, 1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = ActionPolicy(12, kind="gaussian", width=cfg["width"], nfe=cfg["nfe"]).to("cuda")
    policy.set_normalization(x)
    bc = bc_trainer(policy, x, y, seed, folder / "dagger_bc")
    bc.train(n_batches=cfg["goal_updates"], progress_bar=False)
    warm = folder / "round_0"
    warm.mkdir(exist_ok=True)
    policy.save_checkpoint(warm / "policy.pt", dict(kind="gaussian", round=0, labels=len(x)))
    torch.save(bc.optimizer.state_dict(), folder / "warm_optimizer.pt")
    warm_comparison = root / "models" / f"goal_clean_gaussian_k1_n{budget}_seed{seed}" / "policy.pt"
    matches = None
    if warm_comparison.exists():
        other, _ = ActionPolicy.load_checkpoint(warm_comparison)
        matches = all(torch.allclose(v.detach().cpu(), other.state_dict()[k], atol=1e-7, rtol=0)
                      for k, v in policy.state_dict().items())
    raw = StudyEnv("goal", teacher=teacher, horizon=cfg["horizon"])
    venv = DummyVecEnv([lambda: raw])
    venv.seed(seed)
    initial = []
    for index in range(budget):
        with np.load(Path("runs/baseline/demonstrations") / f"episode_{index:03d}.npz") as d:
            initial.append(TrajectoryWithRew(obs=d["obs"].copy(), acts=d["acts"].copy(),
                                             infos=None, terminal=False, rews=d["rews"].copy()))
    trainer = ValidDAgger(venv=venv, scratch_dir=folder / "aggregation", expert_policy=OraclePolicy(raw),
                         bc_trainer=bc, expert_trajs=initial, rng=np.random.default_rng(seed),
                         beta_schedule=LinearBetaSchedule(4), custom_logger=bc.logger)
    curve = [dict(round=0, labels=len(x), extra_queries=0, environment_steps=0, updates=cfg["goal_updates"])]
    visited = []
    try:
        for round_number in range(1, cfg["dagger_rounds"] + 1):
            policy.to("cpu")
            collector = trainer.create_trajectory_collector()
            trajectories = rollout.generate_trajectories(trainer.expert_policy, collector,
                sample_until=rollout.make_sample_until(min_timesteps=cfg["dagger_round_steps"], min_episodes=1),
                deterministic_policy=True, rng=collector.rng)
            for t in trajectories:
                info = t.infos[0]
                visited.append(dict(map_seed=int(info["map_seed"]), branch=int(info["goal_branch"]),
                                    offset=float(t.obs[0, 0] * 2), heading=float(-t.obs[0, 1] * np.pi)))
            policy.to("cuda")
            destination = folder / f"round_{round_number}"
            destination.mkdir(exist_ok=True)
            torch.save(torch.get_rng_state(), destination / "training_rng.pt")
            trainer.extend_and_update(dict(n_batches=cfg["dagger_round_updates"], progress_bar=False,
                                           log_rollouts_venv=None))
            valid = trainer.valid_transitions
            assert len(valid) == len(x) + raw.expert_queries, (len(valid), len(x), raw.expert_queries)
            policy.save_checkpoint(destination / "policy.pt", dict(kind="gaussian", round=round_number, labels=len(valid)))
            curve.append(dict(round=round_number, labels=len(valid), extra_queries=raw.expert_queries,
                              environment_steps=raw.base.total_env_steps,
                              updates=cfg["goal_updates"] + round_number * cfg["dagger_round_updates"]))
            np.savez_compressed(destination / "labelled_states.npz", obs=valid.obs, acts=valid.acts)
            print(f"DAGGER n={budget} seed={seed} round={round_number} labels={len(valid)}", flush=True)
    finally:
        raw.close()
    # Stream clean expert labels on the same visited maps/goals until the exact query budget is reached.
    clean_obs, clean_acts = [], []
    expert_env = StudyEnv("goal", teacher=teacher, horizon=cfg["horizon"])
    try:
        target = curve[-1]["extra_queries"]
        episode_index = 0
        while len(clean_obs) < target:
            scenario = visited[episode_index % len(visited)]
            episode_index += 1
            obs, info = expert_env.reset(seed=scenario["map_seed"], options=scenario)
            while not expert_env.absorbed and expert_env.base.steps < cfg["horizon"] and len(clean_obs) < target:
                action = expert_env.expert_action()
                clean_obs.append(obs.copy())
                clean_acts.append(action.copy())
                obs, _, _, _, info = expert_env.step(action)
            assert not info["failed"], f"Clean teacher failed matched map: {scenario}"
        assert expert_env.expert_queries == target
    finally:
        expert_env.close()
    clean_obs, clean_acts = np.array(clean_obs), np.array(clean_acts)
    np.savez_compressed(folder / "matched_clean_labels.npz", obs=clean_obs, acts=clean_acts)
    matched_root = folder / "matched_bc"
    matched_root.mkdir(exist_ok=True)
    matched, _ = ActionPolicy.load_checkpoint(warm / "policy.pt", device="cuda")
    optimizer_bc = bc_trainer(matched, x, y, seed, matched_root)
    optimizer_bc.optimizer.load_state_dict(torch.load(folder / "warm_optimizer.pt", map_location="cpu"))
    first_matched = matched_root / "round_0"
    first_matched.mkdir(exist_ok=True)
    shutil.copy2(warm / "policy.pt", first_matched / "policy.pt")
    for point in curve[1:]:
        count, r = point["extra_queries"], point["round"]
        xx, yy = np.concatenate([x, clean_obs[:count]]), np.concatenate([y, clean_acts[:count]])
        assert len(xx) == point["labels"]
        optimizer_bc.set_demonstrations(supervised_loader(xx, yy))
        torch.set_rng_state(torch.load(folder / f"round_{r}" / "training_rng.pt").cpu())
        optimizer_bc.train(n_batches=cfg["dagger_round_updates"], progress_bar=False)
        dest = matched_root / f"round_{r}"
        dest.mkdir(exist_ok=True)
        matched.save_checkpoint(dest / "policy.pt", dict(kind="gaussian", round=r, labels=len(xx)))
    # All training is finished before evaluation, so no evaluation reset can alter the collector.
    for point in curve:
        for method, directory in (("dagger", folder), ("matched_bc", matched_root)):
            destination = directory / f"round_{point['round']}"
            checkpoint, _ = ActionPolicy.load_checkpoint(destination / "policy.pt")
            df = evaluate(checkpoint, cfg, destination, "goal", seed, reference=x,
                          stress=point["round"] == cfg["dagger_rounds"])
            print(f"COST_EVAL {method} n={budget} seed={seed} round={point['round']} success={df.success.mean():.3f}", flush=True)
    (folder / "curve.json").write_text(json.dumps(curve, indent=2))
    (folder / "complete.json").write_text(json.dumps(dict(
        passed=True, budget=budget, seed=seed, initial_labels=len(x),
        final_labels=curve[-1]["labels"], additional_queries=curve[-1]["extra_queries"],
        same_normalization=True, same_warm_start=True, same_updates=True,
        warm_matches_controlled_bc=matches, padding_labels_removed=True,
        initial_implementation="imitation.BC", aggregation="imitation.SimpleDAggerTrainer with valid-transition mask",
        clean_bc_control="Expert drives on learner-visited maps/goals; query count and update schedule match DAgger"), indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/flow_study")
    p.add_argument("--config", default="flow_study/config.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    cfg, root = yaml.safe_load(Path(args.config).read_text()), Path(args.root)
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    with (root / 'logs' / f'dagger_seed{args.seed}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for budget in ([args.budget] if args.budget is not None else cfg["budgets"]):
            train_budget(root, cfg, budget, args.seed)


if __name__ == "__main__":
    main()
