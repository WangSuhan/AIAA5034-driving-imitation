"""Expert datasets: paired intention-hidden branches and controlled recovery coverage."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from flow_study.environment import StudyEnv


def collect(env, teacher, map_seed, branch, distance, offset=0., heading=0.):
    native, info = env.reset(seed=map_seed, options=dict(map_seed=map_seed, branch=branch,
            approach_distance=distance, offset=offset, heading=heading))
    goal, free, actions, poses, phases = [], [], [], [], []
    for _ in range(env.horizon):
        goal.append(native.copy())
        free.append(env.free_observation())
        poses.append([info["x"], info["y"], info["yaw"]])
        phases.append(info["phase"])
        action = teacher.predict(native, deterministic=True)[0]
        actions.append(action.copy())
        native, _, _, truncated, info = env.step(action)
        if env.absorbed or truncated:
            break
    if not info["arrived"] or info["failed"]:
        raise RuntimeError(f"Expert failed required data case: {map_seed,branch,distance,offset,heading,info}")
    return dict(obs_goal=np.array(goal, np.float32), obs_free=np.array(free, np.float32),
                acts=np.array(actions, np.float32), xy_yaw=np.array(poses, np.float32), phases=np.array(phases),
                map_seed=np.array(map_seed), branch=np.array(branch), offset=np.array(offset),
                heading=np.array(heading), approach_distance=np.array(distance))


def build(root, config):
    root = Path(root)
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    if (data_root / "checks.json").exists():
        return
    torch.set_num_threads(2)
    teacher_path = Path("runs/ppo_expert/expert.zip")
    teacher = PPO.load(teacher_path, device="cpu").policy
    env = StudyEnv("goal", teacher=teacher, horizon=config["horizon"])
    metadata = []
    try:
        for split, seeds in (("train", range(max(config["budgets"]) // 2)),
                             ("validation", config["validation_maps"]), ("test", config["test_maps"])):
            folder = data_root / "free" / split
            folder.mkdir(parents=True, exist_ok=True)
            for map_seed in seeds:
                pair = []
                for branch in (0, 1):
                    episode = collect(env, teacher, map_seed, branch, config["free_start_distance"])
                    np.savez_compressed(folder / f"map{map_seed}_branch{branch}.npz", **episode)
                    pair.append(episode)
                    metadata.append(dict(split=split, task="free", map_seed=map_seed, branch=branch,
                                         valid_labels=len(episode["acts"]), source="frozen_PPO"))
                np.testing.assert_allclose(pair[0]["obs_free"][0], pair[1]["obs_free"][0], atol=1e-6, rtol=0)
                assert not np.allclose(pair[0]["obs_goal"][0], pair[1]["obs_goal"][0])
                print(f"PAIRED {split} map={map_seed}: goal-free observations match, expert goals differ", flush=True)
        recovery = data_root / "goal_recovery"
        recovery.mkdir(exist_ok=True)
        for index in range(max(config["budgets"])):
            sign = -1 if (index // 2) % 2 == 0 else 1
            episode = collect(env, teacher, index, index % 2, 18., offset=sign * .8, heading=-sign * .08)
            np.savez_compressed(recovery / f"episode_{index:03d}.npz", **episode)
            metadata.append(dict(split="train", task="goal_recovery", map_seed=index, branch=index % 2,
                                 valid_labels=len(episode["acts"]), source="frozen_PPO"))
            print(f"RECOVERY episode={index} labels={len(episode['acts'])}", flush=True)
        # Expert reference for the exact goal-conditioned test conditions; never used for fitting.
        expert_checks = []
        for map_seed in config["test_maps"]:
            for branch in (0, 1):
                for offset in config["goal_offsets"]:
                    episode = collect(env, teacher, map_seed, branch, 18., offset, -np.sign(offset) * config["goal_heading"])
                    expert_checks.append(dict(map_seed=map_seed, branch=branch, offset=offset, success=True,
                                              steps=len(episode["acts"])))
    finally:
        env.close()
    checks = dict(passed=True,paired_start_observation_equal=True, hidden_goal_removed=True,
                  train_maps=list(range(max(config["budgets"]) // 2)),
                  validation_maps=config["validation_maps"], test_maps=config["test_maps"],
                  test_expert_episodes=expert_checks, teacher_sha256=hashlib.sha256(teacher_path.read_bytes()).hexdigest(),
                  metadata=metadata, padding_used_as_supervised_labels=False)
    (data_root / "checks.json").write_text(json.dumps(checks, indent=2))


def load_episodes(root, task, budget, regime="clean", split="train"):
    root = Path(root)
    episodes = []
    if task == "free":
        folder = root / "data" / "free" / split
        files = sorted(folder.glob("*.npz"))
        if split == "train":
            files = files[:budget]
        for file in files:
            with np.load(file) as d:
                episodes.append(dict(obs=d["obs_free"].copy(), acts=d["acts"].copy(),
                                     map_seed=int(d["map_seed"]), branch=int(d["branch"])))
    else:
        for index in range(budget):
            use_recovery = regime == "mixed" and index >= budget // 2
            path = (root / "data" / "goal_recovery" / f"episode_{index:03d}.npz" if use_recovery else
                    Path("runs/baseline/demonstrations") / f"episode_{index:03d}.npz")
            with np.load(path) as d:
                if use_recovery:
                    obs, acts = d["obs_goal"].copy(), d["acts"].copy()
                else:
                    mask = d["obs"][:-1, -1] == 0
                    obs, acts = d["obs"][:-1][mask].copy(), d["acts"][mask].copy()
                episodes.append(dict(obs=obs, acts=acts, map_seed=index, branch=index % 2))
    return episodes


def windows(episodes, chunk, decision_repeat=1):
    obs, actions = [], []
    for episode in episodes:
        for step in range(len(episode["acts"]) - chunk + 1):
            obs.append(episode["obs"][step])
            actions.append(episode["acts"][step:step + chunk, 0])
        for _ in range(decision_repeat - 1):
            obs.append(episode["obs"][0])
            actions.append(episode["acts"][:chunk, 0])
    return np.array(obs, np.float32), np.array(actions, np.float32)


if __name__ == "__main__":
    config = yaml.safe_load(Path("flow_study/config.yaml").read_text())
    build("runs/flow_study", config)
