"""Select and record actual checkpoint rollouts, including an explicitly labelled DAgger stress test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from lane_env import LaneKeepingEnv, wrap_angle


def start_scenario(env, scenario):
    obs, info = env.reset(seed=scenario["map_seed"], options=dict(
        map_seed=scenario["map_seed"], branch=scenario["branch"], offset=scenario["offset"], heading=scenario["heading"]))
    distance, speed = scenario.get("approach_distance", 18.), scenario.get("speed", 8.)
    if distance != 18. or speed != 8.:
        v = env.sim.vehicle
        lane = v.navigation.current_ref_lanes[0]
        s = lane.length - distance
        v.set_position(lane.position(s, scenario["offset"]))
        v.set_heading_theta(lane.heading_theta_at(s) + scenario["heading"])
        v.set_velocity(v.heading, value=speed)
        env.previous_lateral, env.previous_heading = scenario["offset"], -scenario["heading"]
        obs = env.observe()
        env.last_obs, env.last_info = obs.copy(), env.make_info()
        info = env.last_info.copy()
    return obs, info


def road_geometry(env):
    lanes = []
    for start, roads in env.sim.current_map.road_network.graph.items():
        for end, entries in roads.items():
            if start.startswith("-") or end.startswith("-"):
                continue
            for lane in entries:
                s = np.linspace(0, lane.length, max(30, int(lane.length * 4)))
                left = [lane.position(x, -lane.width_at(x) / 2).tolist() for x in s]
                right = [lane.position(x, lane.width_at(x) / 2).tolist() for x in s]
                center = [lane.position(x, 0).tolist() for x in s]
                branch = None
                for node in (start, end):
                    if node.startswith("1Q"):
                        branch = int(node.split("_")[0][2:])
                        break
                lanes.append(dict(start=start, end=end, branch=branch,
                    phase="approach" if start in (">", ">>") else "fork_curve" if start == ">>>" else "exit_straight",
                    center=center, polygon=left + right[::-1], left=left, right=right))
    return lanes


def pose(env, info, step, action):
    v = env.sim.vehicle
    return dict(step=step, time=step * .1, x=float(v.position[0]), y=float(v.position[1]),
                yaw=float(v.heading_theta), steer=float(action), lateral_m=float(info["lateral_m"]),
                heading_rad=float(info["heading_rad"]), speed_mps=float(info["speed_mps"]),
                arrived=bool(info["arrived"]), failed=bool(info["failed"]))


def rollout(env, policy, scenario):
    obs, info = start_scenario(env, scenario)
    geometry = road_geometry(env)
    frames = [pose(env, info, 0, 0.)]
    observations, actions = [], []
    for step in range(400):
        action = policy.predict(obs, deterministic=True)[0]
        observations.append(obs.copy())
        actions.append(action.copy())
        obs, _, _, truncated, info = env.step(action)
        frames.append(pose(env, info, step + 1, action[0]))
        if env.absorbed or truncated:
            break
    point = np.array([frames[-1]["x"], frames[-1]["y"]])
    target_lanes = [g for g in geometry if g["branch"] in (None, scenario["branch"])]
    distances = [np.linalg.norm(np.array(g["center"]) - point, axis=1).min() for g in target_lanes]
    phase = target_lanes[int(np.argmin(distances))]["phase"]
    reason = "arrived" if info["arrived"] and not info["failed"] else (
        "lateral_threshold" if abs(info["lateral_m"]) > 1.6 else "metadrive_out_of_road_or_collision" if info["failed"] else "timeout")
    return dict(scenario=scenario, frames=frames, geometry=geometry, result=dict(
        success=bool(info["arrived"] and not info["failed"]), failed=bool(info["failed"]),
        terminal_phase=phase, reason=reason, steps=len(actions), lateral_m=float(info["lateral_m"]),
        wrong_branch=bool(info["wrong_branch"]), route_completion=float(info["route_completion"]))), np.array(observations), np.array(actions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/videos")
    args = p.parse_args()
    torch.set_num_threads(2)
    out = Path(args.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    expert_path = Path("runs/ppo_expert/expert.zip")
    bc_path = Path("runs/baseline/bc_n2_seed2/policy.pt")
    dagger_path = Path("runs/baseline/dagger_n2_seed0/policy.pt")
    expert = PPO.load(expert_path, device="cpu").policy
    bc = ActorCriticPolicy.load(bc_path, device="cpu")
    dagger = ActorCriticPolicy.load(dagger_path, device="cpu")
    common = dict(map_seed=1000, branch=1, offset=-.8, heading=.08, approach_distance=18., speed=8.)
    definitions = [
        ("01_ppo_success", "PPO 专家：成功", expert, expert_path, common, True, False),
        ("02_bc_success", "BC：成功", bc, bc_path, dict(common, offset=0., heading=0.), True, False),
        ("03_bc_failure", "BC：分叉处失败", bc, bc_path, common, False, False),
        ("04_dagger_success", "DAgger：成功", dagger, dagger_path, common, True, False),
    ]
    manifest = []
    env = LaneKeepingEnv()
    def save_case(key, title, policy, path, scenario, expected, stress, recorded=None):
        data, observations, actions = recorded if recorded else rollout(env, policy, scenario)
        assert data["result"]["success"] == expected, (key, data["result"])
        if not expected:
            assert data["result"]["failed"] and data["result"]["terminal_phase"] == "fork_curve", (key, data["result"])
        data.update(id=key, title=title, algorithm=key.split("_")[1], checkpoint=str(path),
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    stress_test=stress, original_benchmark_has_dagger_failure=False,
                    physics="MetaDrive Bullet; deterministic checkpoint actions; no substituted steering")
        (out / "cases" / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
        np.savez_compressed(out / "cases" / f"{key}.npz", obs=observations, acts=actions)
        manifest.append({k: data[k] for k in ("id", "title", "checkpoint", "checkpoint_sha256", "scenario", "result", "stress_test")})
        print(f"RECORDED {key}: {data['result']}", flush=True)
    try:
        for definition in definitions:
            save_case(*definition)
        candidates = []
        for distance in (6., 3., 1., .25):
            for offset in (-.8, -.5, 0., .5, .8):
                for heading in (-.12, .12, -.20, .20, -.30, .30):
                    candidates.append(dict(common, approach_distance=distance, offset=offset, heading=heading))
        # Prefer modest stress, and an example that the PPO expert can still handle.
        candidates.sort(key=lambda s: abs(s["heading"]) * 5 + abs(s["offset"]) + (18 - s["approach_distance"]) / 18)
        search = []
        fallback = None
        chosen = None
        for scenario in candidates:
            data = rollout(env, dagger, scenario)
            result = data[0]["result"]
            record = dict(scenario=scenario, **result)
            search.append(record)
            if result["failed"] and result["terminal_phase"] == "fork_curve" and result["steps"] >= 3:
                teacher_result = rollout(env, expert, scenario)[0]["result"]
                record["ppo_success_same_condition"] = teacher_result["success"]
                if fallback is None:
                    fallback = (scenario, data)
                if teacher_result["success"]:
                    chosen = (scenario, data)
                    break
            if len(search) % 20 == 0:
                print(f"STRESS SEARCH checked={len(search)} fork_failures={sum(r['failed'] and r['terminal_phase']=='fork_curve' for r in search)}", flush=True)
        chosen = chosen or fallback
        (out / "stress_search.json").write_text(json.dumps(search, ensure_ascii=False, indent=2))
        if chosen is None:
            raise RuntimeError("No genuine DAgger fork failure found; do not fabricate a failure clip")
        scenario, data = chosen
        save_case("05_dagger_failure", "DAgger：压力测试下分叉处失败", dagger, dagger_path,
                  scenario, False, True, recorded=data)
    finally:
        env.close()
    (out / "manifest.json").write_text(json.dumps(dict(
        order=[m["id"] for m in manifest], clips=manifest,
        note="DAgger had zero failures in the original benchmark. Its failure clip uses the explicitly shown stronger initial state.",
        selection="Illustrative success/failure examples, not estimates of algorithm failure rates"), ensure_ascii=False, indent=2))
    print("ALL FIVE GENUINE CASES RECORDED", flush=True)


if __name__ == "__main__":
    main()
