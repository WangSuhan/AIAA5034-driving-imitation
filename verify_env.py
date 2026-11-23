"""Validate physics, both routes, fixed horizons, and GPU; draw the actual Y map."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env
from lane_env import LaneKeepingEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="runs/verification")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda":
        assert torch.cuda.is_available(), "GPU access is required"
        x = torch.ones((128, 128), device="cuda")
        assert float((x @ x).mean()) == 128.
    env = LaneKeepingEnv(horizon=400)
    results = []
    fig, ax = plt.subplots(figsize=(10, 8))
    try:
        check_env(env, warn=True)
        for map_seed in (0, 1, 1000):
            for branch in (0, 1):
                for offset in (0.0, -0.8, 0.8):
                    obs, _ = env.reset(seed=123, options=dict(map_seed=map_seed, branch=branch,
                                                            offset=offset, heading=-np.sign(offset) * .08))
                    assert obs.shape == (12,) and np.isfinite(obs).all()
                    route = list(env.sim.vehicle.navigation.checkpoints)
                    assert route[-1] == env.sim.current_map.blocks[-1].get_socket(branch).positive_road.end_node
                    if map_seed == 0 and branch == 0 and offset == 0:
                        for start, roads in env.sim.current_map.road_network.graph.items():
                            for end, lanes in roads.items():
                                if start.startswith("-") or end.startswith("-"):
                                    continue
                                for lane in lanes:
                                    s = np.linspace(0, lane.length, 160)
                                    center = np.array([lane.position(v, 0) for v in s])
                                    ax.plot(center[:, 0], center[:, 1], color="0.8", lw=14, zorder=0)
                                    ax.plot(center[:, 0], center[:, 1], color="white", lw=1, linestyle="--")
                    xy = []
                    for step in range(env.horizon):
                        obs, _, terminated, truncated, info = env.step(env.expert_action())
                        assert not terminated
                        assert truncated == (step == env.horizon - 1)
                        assert np.isfinite(obs).all()
                        if info["active"]:
                            xy.append([info["x"], info["y"]])
                    results.append(dict(info, branch=branch, offset=offset))
                    print(json.dumps(results[-1]), flush=True)
                    assert info["arrived"] and not info["failed"] and not info["wrong_branch"], info
                    if map_seed == 0 and offset == 0:
                        xy = np.array(xy)
                        ax.plot(xy[:, 0], xy[:, 1], lw=2, label=f"Expert target branch {branch}")
        # A deliberate departure must pad to the same horizon and latch failure.
        env.reset(seed=0, options=dict(map_seed=0, offset=0.0, heading=0.0))
        saw_failure = False
        for step in range(env.horizon):
            obs, _, _, truncated, info = env.step(np.array([1.], np.float32))
            saw_failure |= info["failed"]
            assert truncated == (step == env.horizon - 1)
        assert saw_failure and obs[-1] == 1.
    finally:
        env.close()
    ax.set_aspect("equal")
    ax.set(title="Actual MetaDrive Y junction and expert routes", xlabel="World x (m)", ylabel="World y (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "y_junction.png", dpi=170)
    (out / "verification.json").write_text(json.dumps(dict(
        device=args.device, gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        expert_episodes=results, fixed_horizon_failure_padding=True), indent=2))
    print("VERIFICATION PASSED", flush=True)


if __name__ == "__main__":
    main()
