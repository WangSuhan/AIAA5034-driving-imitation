"""Collect frozen PPO demonstrations with paired hidden intentions and disjoint scenarios."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from obstacle_study.environment import ObstacleEnv


def collect(env, scenario_id, side):
    obs, info = env.reset(seed=scenario_id, options=dict(scenario_id=scenario_id, side=side))
    obs_array, acts, poses, teacher_obs, clearances = [], [], [], [], []
    geometry = env.geometry()
    for _ in range(env.horizon):
        obs_array.append(obs.copy())
        teacher_obs.append(env.last_teacher_obs.copy())
        poses.append([info["x"], info["y"], info["yaw"]])
        clearances.append(info["min_clearance"])
        action = env.expert_action()
        acts.append(action.copy())
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    if not info["success"] or info["failed"]:
        raise RuntimeError(f"PPO expert failed scenario={scenario_id}, side={side}: {info}")
    episode = dict(obs=np.asarray(obs_array, np.float32), acts=np.asarray(acts, np.float32),
        xy_yaw=np.asarray(poses, np.float32), obs_teacher=np.asarray(teacher_obs, np.float32),
        running_min_clearance=np.asarray(clearances, np.float32),
        terminal_xy_yaw=np.asarray([info["x"], info["y"], info["yaw"]], np.float32),
        scenario_id=np.array(scenario_id), map_seed=np.array(scenario_id), side=np.array(side),
        success=np.array(info["success"]), min_clearance=np.array(info["min_clearance"]))
    return episode, info, geometry


def build(root="runs/obstacle_study", teacher_path="runs/ppo_expert/expert.zip", horizon=180):
    root = Path(root)
    out = root / "data"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    teacher = PPO.load(teacher_path, device="cpu").policy
    env = ObstacleEnv(horizon=horizon, teacher=teacher)
    rows, geometry, files, paired_checks = [], {}, {}, []
    try:
        for split, scenarios in (("train", range(4)), ("validation", range(700, 703)),
                                 ("test", range(1100, 1105))):
            folder = out / split
            folder.mkdir(exist_ok=True)
            for scenario_id in scenarios:
                pair = []
                for side in (-1, 1):
                    episode, info, geom = collect(env, scenario_id, side)
                    file = folder / f"scenario{scenario_id:04d}_side{side:+d}.npz"
                    np.savez_compressed(file, **episode)
                    files[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
                    rows.append(dict(info, split=split, side=side,
                        labels=len(episode["acts"]), source="frozen_PPO_reference_transfer"))
                    geometry[str(scenario_id)] = geom
                    pair.append(episode)
                    print(f"EXPERT {split} scenario={scenario_id} side={side:+d} labels={len(episode['acts'])} clearance={info['min_clearance']:.3f}", flush=True)
                difference = float(np.max(np.abs(pair[0]["obs"][0]-pair[1]["obs"][0])))
                separation = float(np.linalg.norm(pair[0]["acts"][:10]-pair[1]["acts"][:10]))
                assert difference == 0., f"Hidden side leaked into student observation: {difference}"
                assert separation > .1, f"Initial expert action chunks insufficiently separated: {separation}"
                paired_checks.append(dict(split=split, scenario_id=scenario_id,
                    initial_observation_max_abs_difference=difference, initial_chunk_separation_l2=separation))
    finally:
        env.close()
    sources = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
        (teacher_path, "obstacle_study/environment.py", "obstacle_study/data.py")}
    (out / "geometry.json").write_text(json.dumps(geometry, indent=2))
    checks = dict(passed=all(r["success"] and not r["failed"] for r in rows),
        expert_source="frozen PPO originally trained on Y-road route following, transferred using privileged smooth reference features",
        teacher_checkpoint=teacher_path, source_sha256=sources, data_sha256=files,
        train_scenarios=list(range(4)), validation_scenarios=list(range(700,703)),
        test_scenarios=list(range(1100,1105)), observations=16, expert_observations=12,
        paired_checks=paired_checks, expert_episodes=rows, expert_steps=sum(r["labels"] for r in rows),
        initial_distance_to_obstacle_center_m=24., padding_used_as_supervised_labels=False,
        student_observation_contains_hidden_side=False, native_dynamics=True, native_static_bullet_obstacle=True)
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "expert_episodes.csv", index=False)
    print(json.dumps(dict(passed=checks["passed"], expert_episodes=len(rows), train_labels=sum(r["labels"] for r in rows if r["split"]=="train"))), flush=True)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs/obstacle_study")
    parser.add_argument("--teacher", default="runs/ppo_expert/expert.zip")
    parser.add_argument("--horizon", type=int, default=180)
    args = parser.parse_args()
    build(args.root, args.teacher, args.horizon)
