"""Offline prediction error on independent PPO trajectories, versus closed-loop failures."""
import argparse
import json
from pathlib import Path
import numpy as np
import imageio.v3 as iio
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from lane_env import LaneKeepingEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--expert", default="runs/ppo_expert/expert.zip")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path(args.run)
    teacher = PPO.load(args.expert, device=args.device).policy
    env = LaneKeepingEnv(400, teacher=teacher)
    observations, actions = [], []
    try:
        for seed in range(600, 605):
            for branch in (0, 1):
                obs, _ = env.reset(seed=seed, options=dict(map_seed=seed, branch=branch, offset=0., heading=0.))
                while not env.absorbed and env.steps < env.horizon:
                    action = env.expert_action()
                    observations.append(obs.copy())
                    actions.append(action.copy())
                    obs, _, _, _, _ = env.step(action)
                    if seed == 600 and branch == 1 and env.steps == 35:
                        (root / "plots").mkdir(exist_ok=True)
                        iio.imwrite(root / "plots" / "metadrive_topdown.png", env.render())
                assert env.arrived and not env.failed, "Expert failed offline audit map"
    finally:
        env.close()
    obs, acts = np.array(observations), np.array(actions)
    np.savez_compressed(root / "offline_validation.npz", obs=obs, acts=acts)
    results = pd.read_csv(root / "results.csv")
    audit = []
    for (algo, budget, seed), _ in results[results.algorithm != "expert"].groupby(["algorithm", "budget", "seed"]):
        folder = root / f"{algo}_n{budget}_seed{seed}"
        policy = (PPO.load(folder / "policy.zip", device=args.device).policy if algo == "gail"
                  else ActorCriticPolicy.load(folder / "policy.pt", device=args.device))
        predicted = policy.predict(obs, deterministic=True)[0]
        rmse = float(np.sqrt(np.mean((predicted - acts) ** 2)))
        audit.append(dict(algorithm=algo, budget=budget, seed=seed, offline_action_rmse=rmse))
    pd.DataFrame(audit).to_csv(root / "policy_audit.csv", index=False)
    (root / "offline_validation.json").write_text(json.dumps(dict(
        maps=list(range(600, 605)), branches=[0, 1], offset=0., source="ppo_expert",
        samples=len(obs), interpretation="Independent expert-distribution action RMSE, steering in [-1, 1]"), indent=2))
    print(pd.DataFrame(audit).to_string(index=False))


if __name__ == "__main__":
    main()
