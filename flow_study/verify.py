"""Mechanism checks before training: no goal leakage, both exits valid, no padding labels."""
import json
from pathlib import Path
import numpy as np
from flow_study.environment import StudyEnv
from flow_study.data import load_episodes, windows


def main():
    root = Path("runs/flow_study")
    checks = json.loads((root / "data" / "checks.json").read_text())
    assert checks["passed"]
    env = StudyEnv("free")
    tests = []
    try:
        for exit_branch in (0, 1):
            with np.load(root / "data/free/train" / f"map0_branch{exit_branch}.npz") as d:
                tape = d["acts"].copy()
            initial = []
            for hidden in (0, 1):
                obs, info = env.reset(seed=0, options=dict(map_seed=0, branch=hidden, offset=0., heading=0., approach_distance=3.))
                initial.append(obs.copy())
                for action in tape:
                    _, _, _, _, info = env.step(action)
                    if env.absorbed:
                        break
                assert info["arrived"] and not info["failed"] and info["exit_branch"] == exit_branch, info
                tests.append(dict(expert_exit=exit_branch, hidden_internal_goal=hidden, success=True))
            np.testing.assert_allclose(initial[0], initial[1], rtol=0, atol=1e-6)
        env.reset(seed=0, options=dict(map_seed=0, branch=0, offset=0., heading=0., approach_distance=3.))
        for _ in range(100):
            _, _, _, _, info = env.step(np.zeros(1, np.float32))
            if env.absorbed:
                break
        assert info["failed"] and info["phase"] == "fork_curve", info
    finally:
        env.close()
    for task in ("free", "goal"):
        for chunk in (1, 10):
            episodes = load_episodes(root, task, 8)
            obs, acts = windows(episodes, chunk)
            assert np.isfinite(obs).all() and np.isfinite(acts).all()
            assert len(obs) == sum(len(e["acts"]) - chunk + 1 for e in episodes)
            if task == "goal":
                assert (obs[:, -1] == 0).all()
    result = dict(passed=True, any_exit_is_valid_independent_of_hidden_internal_goal=True,
                  identical_physical_start_has_identical_goal_free_observation=True,
                  straight_average_fails_in_fork=True, action_windows_never_cross_absorbing_padding=True,
                  exit_replay_checks=tests)
    (root / "mechanism_checks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
