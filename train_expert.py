"""Train a PPO expert, gate its quality on validation maps, then use it as teacher."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv
from lane_env import LaneKeepingEnv


def validate(model, env, validation_maps):
    rows = []
    for map_seed in validation_maps:
        for branch in (0, 1):
            for offset in (-.8, 0., .8):
                obs, _ = env.reset(seed=map_seed, options=dict(
                    map_seed=map_seed, branch=branch, offset=offset, heading=-np.sign(offset) * .08))
                stable = 0
                recovered = False
                errors = []
                for step in range(env.horizon):
                    obs, _, terminated, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
                    errors.append(abs(info["lateral_m"]))
                    centered = abs(info["lateral_m"]) < .25 and abs(info["heading_rad"]) < .05 and not info["failed"]
                    stable = stable + 1 if centered else 0
                    recovered |= stable >= 20 and step < 150
                    if terminated or truncated or env.absorbed:
                        break
                rows.append(dict(map_seed=map_seed, branch=branch, offset=offset,
                                 success=bool(info["arrived"] and not info["failed"]),
                                 recovered=bool(recovered), lateral_mae=float(np.mean(errors))))
    success = float(np.mean([r["success"] for r in rows]))
    recovery = float(np.mean([r["recovered"] for r in rows if r["offset"] != 0]))
    return dict(success_rate=success, off_center_recovery_rate=recovery, episodes=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/ppo_expert")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=1000000)
    parser.add_argument("--chunk-steps", type=int, default=100352)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; request GPU access or explicitly select cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = LaneKeepingEnv(horizon=400, map_seeds=range(200, 500), expert_training=True)
    venv = DummyVecEnv([lambda: Monitor(raw)])
    if args.resume:
        model = PPO.load(out / "latest.zip", env=venv, device=args.device)
    else:
        model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=2048, batch_size=256,
                    n_epochs=10, gamma=.99, gae_lambda=.95, ent_coef=0.,
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.5),
                    seed=args.seed, device=args.device, verbose=1,
                    tensorboard_log=str(out / "tensorboard"))
    model.set_logger(configure(
        str(out / "training"), ["stdout", "csv", "tensorboard"]))
    history = json.loads((out / "history.json").read_text()) if args.resume and (out / "history.json").exists() else []
    started = time.monotonic()
    previous_elapsed = history[-1]["elapsed_seconds"] if history else 0.
    best_score = max([(r["success_rate"], r["off_center_recovery_rate"]) for r in history], default=(-1., -1.))
    try:
        while model.num_timesteps < args.max_steps:
            model.learn(total_timesteps=args.chunk_steps, reset_num_timesteps=False)
            model.save(out / "latest.zip")
            # Same process-global simulator, but no validation transitions are used for updates.
            report = validate(model, raw, range(500, 505))
            report.update(training_steps=model.num_timesteps, seed=args.seed,
                          device=args.device, elapsed_seconds=time.monotonic() - started + previous_elapsed,
                          lateral_penalty=2.0, heading_penalty=0.5,
                          source="ppo_expert", train_maps=[200, 499], validation_maps=[500, 504])
            history.append({k: v for k, v in report.items() if k != "episodes"})
            print("EXPERT_VALIDATION " + json.dumps(history[-1]), flush=True)
            score = (report["success_rate"], report["off_center_recovery_rate"])
            if score > best_score:
                best_score = score
                model.save(out / "best.zip")
                (out / "best_validation.json").write_text(json.dumps(report, indent=2))
            (out / "history.json").write_text(json.dumps(history, indent=2))
            if report["success_rate"] >= .95 and report["off_center_recovery_rate"] >= .90:
                model.save(out / "expert.zip")
                report["quality_gate_passed"] = True
                report["metadrive_commit"] = subprocess.check_output(
                    ["git", "-C", "vendor/metadrive", "rev-parse", "HEAD"], text=True).strip()
                (out / "validation.json").write_text(json.dumps(report, indent=2))
                print("EXPERT QUALITY GATE PASSED", flush=True)
                return
            # Validation stepped raw env outside VecEnv. Reset PPO's cached rollout state.
            model._last_obs = venv.reset()
            model._last_episode_starts = np.ones((1,), dtype=bool)
    finally:
        venv.close()
    raise RuntimeError("PPO expert did not meet 95% success / 90% recovery; inspect best_validation.json and continue training")


if __name__ == "__main__":
    main()
