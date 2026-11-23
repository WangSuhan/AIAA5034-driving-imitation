"""Replay paired expert controls and their arithmetic mean in the obstacle task."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from obstacle_study.environment import ObstacleEnv
from obstacle_study.models import load_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('runs/obstacle_study'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.root / 'probes'
    out.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.root / 'data', 'test')
    grouped = {}
    for episode in episodes:
        grouped.setdefault(episode['scenario_id'], {})[episode['side']] = episode
    rows, traces, geometries, paired_checks = [], [], {}, []
    sources = {e['file']: e['sha256'] for e in episodes}
    env = ObstacleEnv(horizon=250)
    try:
        for scenario_id, pair in sorted(grouped.items()):
            assert set(pair) == {-1, 1}
            left, right = pair[1], pair[-1]
            np.testing.assert_allclose(left['obs'][0], right['obs'][0], atol=1e-6, rtol=0)
            length = min(len(left['acts']), len(right['acts']))
            mean = ((left['acts'][:length].astype(np.float64) +
                     right['acts'][:length].astype(np.float64)) / 2).astype(np.float32)
            paired_checks.append(dict(scenario_id=scenario_id,
                initial_obs_difference=float(np.max(np.abs(left['obs'][0]-right['obs'][0]))),
                source_lengths=[len(left['acts']), len(right['acts'])],
                mean_length=length, first_mean_action=float(mean[0, 0]),
                initial_chunk_separation=float(np.linalg.norm(left['acts'][:10]-right['acts'][:10]))))
            for name, tape in [('expert_left', left['acts']), ('expert_right', right['acts']),
                               ('arithmetic_mean', mean), ('zero', np.zeros((250, 1), np.float32))]:
                obs, info = env.reset(seed=scenario_id, options={'scenario_id': scenario_id})
                np.testing.assert_allclose(obs, left['obs'][0], atol=1e-6, rtol=0)
                geometries[str(scenario_id)] = env.geometry()
                traces.append(dict(scenario_id=scenario_id, intervention=name, step=0, time_s=0.,
                    steer=0., **{key: info[key] for key in ['x', 'y', 'yaw', 'phase', 'collision', 'success']}))
                terminated = truncated = False
                for step, action in enumerate(tape, start=1):
                    _, _, terminated, truncated, info = env.step(action)
                    traces.append(dict(scenario_id=scenario_id, intervention=name, step=step,
                        time_s=.1*step, steer=float(action[0]),
                        **{key: info[key] for key in ['x', 'y', 'yaw', 'phase', 'collision', 'success']}))
                    if terminated or truncated:
                        break
                reason = ('arrival' if info['success'] else 'collision' if info['collision'] else
                          'boundary' if info['boundary_failure'] else 'timeout' if truncated else 'tape_exhausted')
                result = dict(scenario_id=scenario_id, map_seed=scenario_id, intervention=name,
                    success=bool(info['success']), collision=bool(info['collision']),
                    boundary_failure=bool(info['boundary_failure']), termination_reason=reason,
                    steps=step, min_clearance=float(info['min_clearance']),
                    side_at_pass=int(info['side_at_pass']), phase=info['phase'])
                if name.startswith('expert_'):
                    assert result['success'], result
                rows.append(result)
                print(json.dumps(result), flush=True)
    finally:
        env.close()
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in sources.items())
    assert unchanged and len(rows) == 20
    pd.DataFrame(rows).to_csv(out/'episodes.csv', index=False)
    pd.DataFrame(traces).to_csv(out/'trajectories.csv', index=False)
    (out/'geometry.json').write_text(json.dumps(geometries, indent=2))
    (out/'checks.json').write_text(json.dumps(dict(passed=True, original_sources_unchanged=unchanged,
        source_sha256=sources, paired_checks=paired_checks, no_training=True,
        interpretation='Time-aligned open-loop expert control mean, not a learned statewise conditional-mean policy.'), indent=2))


if __name__ == '__main__':
    main()
