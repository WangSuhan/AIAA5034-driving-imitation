"""Continue saved GAIL generators and discriminators; preserve the original baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv
from imitation.algorithms.adversarial.gail import GAIL
from imitation.data.types import TrajectoryWithRew
from imitation.rewards.reward_nets import BasicRewardNet
from imitation.util import logger
from imitation.util.networks import RunningNorm
from experiment import evaluate, write_json
from lane_env import LaneKeepingEnv
from hybrid_gail import HybridPPO, HybridGAIL


def load_demos(root, budget):
    trajectories = []
    for index in range(budget):
        with np.load(root / "demonstrations" / f"episode_{index:03d}.npz") as data:
            trajectories.append(TrajectoryWithRew(obs=data["obs"].copy(), acts=data["acts"].copy(),
                infos=None, terminal=False, rews=data["rews"].copy()))
    return trajectories


def evaluate_checkpoint(args):
    torch.set_num_threads(2)
    cfg = yaml.safe_load((Path(args.out) / "config.yaml").read_text())
    model = PPO.load(Path(args.checkpoint) / "policy.zip", device="cpu")
    env = LaneKeepingEnv(cfg["horizon"])
    try:
        rows = evaluate(model.policy, env, load_demos(Path(args.source), args.budget), cfg, Path(args.checkpoint))
        print(json.dumps(dict(checkpoint=args.checkpoint, success=float(np.mean([r["success"] for r in rows])),
                             off_center_success=float(np.mean([r["success"] for r in rows if r["offset"] != 0])))), flush=True)
    finally:
        env.close()


def train_one(args):
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU access required")
    set_random_seed(args.seed)
    source, root = Path(args.source), Path(args.out)
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    name = f"gail_n{args.budget}_seed{args.seed}"
    folder, original = root / name, source / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "training_stats.json").exists():
        done = json.loads((folder / "training_stats.json").read_text())
        if done.get("environment_steps", 0) >= args.target_steps and (folder / "evaluation.csv").exists():
            print(f"ALREADY COMPLETE {name}", flush=True)
            return
    checkpoints = sorted((folder / "checkpoints").glob("step_*")) if (folder / "checkpoints").exists() else []
    available = [p for p in checkpoints if (p / "trainer_state.pt").exists()]
    start = available[-1] if available else original
    raw = LaneKeepingEnv(cfg["horizon"])
    venv = DummyVecEnv([lambda: raw])
    venv.seed(args.seed)
    demos = load_demos(source, args.budget)
    learner_cls = HybridPPO if args.cpu_rollouts else PPO
    trainer_cls = HybridGAIL if args.cpu_rollouts else GAIL
    learner = learner_cls.load(start / "policy.zip", env=venv, device="cuda")
    reward = BasicRewardNet(raw.observation_space, raw.action_space, use_next_state=False,
                           use_done=False, normalize_input_layer=RunningNorm, hid_sizes=(64, 64))
    reward.load_state_dict(torch.load(start / "reward_net.pt", map_location="cpu"))
    log = logger.configure(str(folder / f"training_from_{learner.num_timesteps}"), ["csv"])
    trainer = trainer_cls(demonstrations=demos, demo_batch_size=64, gen_replay_buffer_capacity=cfg["ppo_steps"] * 4,
                   n_disc_updates_per_round=4, venv=venv, gen_algo=learner, reward_net=reward,
                   custom_logger=log, allow_variable_horizon=False)
    trainer._global_step = learner.num_timesteps // cfg["ppo_steps"]
    trainer._disc_step = trainer._global_step * 4
    if (start / "trainer_state.pt").exists():
        state = torch.load(start / "trainer_state.pt", map_location="cuda")
        trainer._disc_opt.load_state_dict(state["disc_optimizer"])
        trainer._gen_replay_buffer = state["replay_buffer"]
        trainer._global_step, trainer._disc_step = state["global_step"], state["disc_step"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
    original_stats = json.loads((original / "training_stats.json").read_text())
    write_json(folder / "continuation.json", dict(source=str(original),
        source_policy_sha256=hashlib.sha256((original / "policy.zip").read_bytes()).hexdigest(),
        original_steps=32768, target_steps=args.target_steps, seed=args.seed, budget=args.budget,
        restores=["PPO weights and optimizer", "discriminator weights and RunningNorm"],
        first_continuation_disc_optimizer="reset: original baseline did not save discriminator optimizer",
        first_continuation_replay_buffer="rebuilt: original baseline did not save generator replay",
        new_checkpoints="include discriminator optimizer, replay buffer and RNG states",
        environment_reward=0., fixed_horizon=cfg["horizon"], physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        resume_checkpoint=str(start), rollout_inference="cpu" if args.cpu_rollouts else "cuda",
        gradient_device="cuda", numerical_reproducibility="CPU rollout sampling uses the CPU torch RNG; exact CUDA-only trajectories are not promised"))
    with (folder / "sessions.jsonl").open("a") as sessions:
        sessions.write(json.dumps(dict(start_checkpoint=str(start), start_steps=learner.num_timesteps,
                       rollout_inference="cpu" if args.cpu_rollouts else "cuda", gradient_device="cuda",
                       physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))) + "\n")
    started = time.monotonic()
    checkpoint = start
    try:
        while learner.num_timesteps < args.target_steps:
            steps = min(args.chunk_steps, args.target_steps - learner.num_timesteps)
            trainer.train(total_timesteps=steps)
            if args.cpu_rollouts:
                assert next(learner.policy.parameters()).is_cuda
                assert next(reward.parameters()).is_cuda
            checkpoint = folder / "checkpoints" / f"step_{learner.num_timesteps:09d}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            learner.save(checkpoint / "policy.zip")
            torch.save(reward.state_dict(), checkpoint / "reward_net.pt")
            torch.save(dict(disc_optimizer=trainer._disc_opt.state_dict(), replay_buffer=trainer._gen_replay_buffer,
                            global_step=trainer._global_step, disc_step=trainer._disc_step,
                            python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                       checkpoint / "trainer_state.pt")
            print(f"SAVED {name} steps={learner.num_timesteps}", flush=True)
            # Evaluation has its own process so it cannot disturb MetaDrive's process-global engine or rollout state.
            subprocess.run([sys.executable, __file__, "--evaluate", "--source", str(source), "--out", str(root),
                            "--checkpoint", str(checkpoint), "--budget", str(args.budget)], check=True)
            history = []
            for p in sorted((folder / "checkpoints").glob("step_*/evaluation.csv")):
                d = pd.read_csv(p)
                history.append(dict(steps=int(p.parent.name.split("_")[1]), success=float(d.success.mean()),
                                    off_center_success=float(d[d.condition == "off_center"].success.mean())))
            write_json(folder / "learning_curve.json", history)
        for filename in ("policy.zip", "reward_net.pt", "trainer_state.pt", "evaluation.csv", "traces.csv", "map_geometry.json"):
            shutil.copy2(checkpoint / filename, folder / filename)
        session_seconds = time.monotonic() - started
        resumed_continuation = start != original
        write_json(folder / "training_stats.json", dict(original_stats,
                   environment_steps=learner.num_timesteps, continued_steps=learner.num_timesteps - 32768,
                   continuation_seconds=None if resumed_continuation else session_seconds,
                   last_continuation_session_seconds=session_seconds,
                   training_seconds=None if resumed_continuation else original_stats["training_seconds"] + session_seconds,
                   cumulative_wall_clock_known=not resumed_continuation))
    finally:
        raw.close()
    print(f"DONE {name} steps={learner.num_timesteps}", flush=True)


def run_matrix(args):
    root, source = Path(args.out).resolve(), Path(args.source).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    cfg = yaml.safe_load((source / "config.yaml").read_text())
    cfg["gail_steps"] = args.target_steps
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    def gpu_worker(index):
        selected_seeds = [args.seed_only] if args.seed_only is not None else cfg["seeds"]
        for seed in selected_seeds[index::len(args.gpus)]:
            for budget in cfg["budgets"]:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus[index], OMP_NUM_THREADS="2", SDL_VIDEODRIVER="dummy",
                           MPLCONFIGDIR=str(Path('.runtime/matplotlib').resolve()), HF_HOME=str(Path('.runtime/huggingface').resolve()))
                cmd = [sys.executable, __file__, "--worker", "--source", str(source), "--out", str(root),
                       "--seed", str(seed), "--budget", str(budget), "--target-steps", str(args.target_steps),
                       "--chunk-steps", str(args.chunk_steps)]
                if args.cpu_rollouts:
                    cmd.append("--cpu-rollouts")
                print(f"START budget={budget} seed={seed} GPU={args.gpus[index]}", flush=True)
                with (root / "logs" / f"gail_n{budget}_seed{seed}.log").open("a") as log:
                    subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                print(f"DONE budget={budget} seed={seed}", flush=True)
    if not args.merge_only:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(gpu_worker, range(len(args.gpus))))
    pending = []
    for seed in cfg["seeds"]:
        for budget in cfg["budgets"]:
            stats_path = root / f"gail_n{budget}_seed{seed}" / "training_stats.json"
            if not stats_path.exists() or json.loads(stats_path.read_text()).get("environment_steps", 0) < args.target_steps:
                pending.append((budget, seed))
    if pending:
        print(f"Other workers still running; defer merge. Pending={pending}", flush=True)
        return
    old = pd.read_csv(source / "results.csv")
    frames = [old[old.algorithm != "gail"]]
    for seed in cfg["seeds"]:
        for budget in cfg["budgets"]:
            folder = root / f"gail_n{budget}_seed{seed}"
            frame = pd.read_csv(folder / "evaluation.csv")
            frame["algorithm"], frame["budget"], frame["seed"] = "gail", budget, seed
            frame["additional_expert_queries"] = 0
            frames.append(frame)
            for algo in ("bc", "dagger"):
                link = root / f"{algo}_n{budget}_seed{seed}"
                if not link.exists():
                    link.symlink_to(source / link.name, target_is_directory=True)
    for name in ("expert", "demonstrations"):
        if not (root / name).exists():
            (root / name).symlink_to(source / name, target_is_directory=True)
    pd.concat(frames, ignore_index=True).to_csv(root / "results.csv", index=False)
    write_json(root / "manifest.json", dict(config=cfg, source=str(source), physical_gpus=args.gpus,
               initialized_from_steps=32768, continued_to_steps=args.target_steps,
               rollout_inference="cpu" if args.cpu_rollouts else "cuda", gradient_device="cuda",
               protocol="Same demos, reward network architecture, PPO settings and fixed-horizon task as baseline"))
    subprocess.run([sys.executable, "plot_results.py", "--run", str(root)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="runs/baseline")
    p.add_argument("--out", default="runs/gail_continued")
    p.add_argument("--gpus", nargs="+", default=["0", "1", "2"])
    p.add_argument("--target-steps", type=int, default=294912)
    p.add_argument("--chunk-steps", type=int, default=65536)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--budget", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--checkpoint")
    p.add_argument("--seed-only", type=int)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--cpu-rollouts", action="store_true")
    args = p.parse_args()
    if args.target_steps % 1024 or args.chunk_steps % 1024:
        raise ValueError("Training budgets must be multiples of PPO's 1024-step rollout")
    evaluate_checkpoint(args) if args.evaluate else train_one(args) if args.worker else run_matrix(args)


if __name__ == "__main__":
    main()
