"""Closed-loop evaluation with task-specific success and spatial failure attribution."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from flow_study.environment import StudyEnv
from flow_study.models import ChunkController, ActionPolicy


def evaluate(policy, config, folder, task, seed, reference=None, maps=None, repeats=None, fresh=False,
             stress=True, save_traces=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    maps = config["test_maps"] if maps is None else list(maps)
    repeats = (config["free_repeats"] if task == "free" else 1) if repeats is None else repeats
    scenarios = []
    for map_seed in maps:
        if task == "free":
            for repeat in range(repeats):
                scenarios.append(dict(map_seed=map_seed, branch=0, offset=0., heading=0.,
                                      approach_distance=config["free_start_distance"], repeat=repeat, condition="free"))
        else:
            for branch in (0, 1):
                for offset in config["goal_offsets"]:
                    scenarios.append(dict(map_seed=map_seed, branch=branch, offset=offset,
                                          heading=-np.sign(offset) * config["goal_heading"], approach_distance=18.,
                                          repeat=0, condition="centered" if offset == 0 else "off_center"))
                if stress:
                    for offset in (-.8, .8):
                        scenarios.append(dict(map_seed=map_seed, branch=branch, offset=offset,
                                              heading=-np.sign(offset) * .3, approach_distance=1.,
                                              repeat=0, condition="stress"))
    tree = None
    scales = np.array([8., np.pi / .1, 5.])
    if task == "goal" and reference is not None:
        tree = cKDTree(reference[:, :3] * scales)
    env = StudyEnv(task, horizon=config["horizon"])
    rows, traces = [], []
    try:
        for episode_id, scenario in enumerate(scenarios):
            obs, info = env.reset(seed=scenario["map_seed"], options=scenario)
            latent_seed = int(seed * 1000003 + scenario["map_seed"] * 101 +
                              scenario["repeat"] * 13 + scenario["branch"] * 7 + round((scenario["offset"] + 2) * 10))
            controller = ChunkController(policy, latent_seed, fresh=fresh) if isinstance(policy, ActionPolicy) else None
            lateral, states, speeds = [], [], []
            stable, recovered = 0, None
            reached_fork = False
            latencies = []
            for step in range(config["horizon"]):
                before = obs.copy()
                if controller is not None:
                    action = controller.action(obs)
                else:
                    started = time.perf_counter()
                    action = policy.predict(obs, deterministic=True)[0]
                    latencies.append((time.perf_counter() - started) * 1000)
                obs, _, _, truncated, info = env.step(action)
                lateral.append(info["lateral_m"])
                speeds.append(info["speed_mps"])
                states.append(before)
                reached_fork |= info["phase"] != "approach"
                good = abs(info["lateral_m"]) < .25 and abs(info["heading_rad"]) < .05 and info["speed_mps"] > 2.5 and not info["failed"]
                stable = stable + 1 if good else 0
                if stable >= config["recovery_stable_steps"] and recovered is None:
                    recovered = step + 1
                if save_traces:
                    traces.append(dict(episode=episode_id, map_seed=scenario["map_seed"], branch=scenario["branch"],
                        repeat=scenario["repeat"], condition=scenario["condition"], offset=scenario["offset"],
                        step=step + 1, time=(step + 1) * .1, x=info["x"], y=info["y"], yaw=info["yaw"],
                        lateral_m=info["lateral_m"], heading_rad=info["heading_rad"], phase=info["phase"],
                        failed=info["failed"], arrived=info["arrived"], steer=float(action[0])))
                if env.absorbed or truncated:
                    break
            failure_phase = info["phase"] if info["failed"] else "timeout" if not info["arrived"] else "none"
            times = controller.latencies if controller is not None else latencies
            rows.append(dict(**scenario, success=int(info["arrived"] and not info["failed"]),
                failed=int(info["failed"]), failure_phase=failure_phase, reached_fork=int(reached_fork),
                exit_branch=info["exit_branch"], branch_switches=info["branch_switches"], active_steps=step + 1,
                lateral_mae=float(np.abs(lateral).mean()), max_lateral=float(np.abs(lateral).max()),
                mean_speed=float(np.mean(speeds)), recovery_success=int(recovered is not None and recovered <= config["recovery_deadline_steps"]),
                recovery_seconds=None if recovered is None else recovered * .1,
                state_ood_fraction=None if tree is None else float((tree.query(np.array(states)[:, :3] * scales)[0] > 1.).mean()),
                inference_median_ms=float(np.median(times)) if len(times) else None,
                inference_p95_ms=float(np.percentile(times, 95)) if len(times) else None))
    finally:
        env.close()
    pd.DataFrame(rows).to_csv(folder / "evaluation.csv", index=False)
    if save_traces:
        pd.DataFrame(traces).to_csv(folder / "traces.csv", index=False)
    return pd.DataFrame(rows)


def density_audit(policy, root, folder, map_seed=1100, samples=512, split="test"):
    root, folder = Path(root), Path(folder)
    prototypes = []
    for branch in (0, 1):
        with np.load(root / "data" / "free" / split / f"map{map_seed}_branch{branch}.npz") as data:
            prototypes.append(data["acts"][:policy.chunk, 0].copy())
            observation = data["obs_free"][0].copy()
    rng = np.random.default_rng(4242)
    noise = rng.normal(size=(samples, policy.chunk)).astype(np.float32)
    uniform = rng.uniform(size=samples).astype(np.float32)
    plans = policy.sample_chunks(np.repeat(observation[None], samples, axis=0), noise, uniform,
                                 deterministic=policy.kind == "gaussian").cpu().numpy()
    left, right = prototypes
    middle, direction = (left + right) / 2, (left - right) / 2
    separation = float(np.linalg.norm(left - right))
    projection = (plans - middle) @ direction / max(float(direction @ direction), 1e-12)
    np.savez_compressed(folder / "action_density.npz", plans=plans, prototypes=np.array(prototypes),
                        projection=projection, observation=observation)
    result = dict(map_seed=map_seed, samples=samples, prototype_separation_l2=separation,
                  between_modes_fraction=float((np.abs(projection) < .25).mean()),
                  prototype_left_probability=float((projection > 0).mean()),
                  note="Projection maps expert left/right action chunks to +1/-1; center 0 is their average")
    (folder / "action_density.json").write_text(json.dumps(result, indent=2))
    return result
