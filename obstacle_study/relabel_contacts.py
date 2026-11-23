"""Reclassify saved evaluation contacts by replaying the original steering only.

No policy is loaded, no checkpoint is changed, and archived evaluations are read-only.
Run one process per training seed: python -m obstacle_study.relabel_contacts --seed 0.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from obstacle_study.environment import ObstacleEnv, wrap


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def write_csv(path, frame):
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def write_labels(path, source, frame, columns):
    """Keep every untouched CSV cell exactly as archived, including decimal text."""
    with source.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    assert len(rows) == len(frame)
    for index, row in enumerate(rows):
        for name in columns:
            row[name] = str(frame.iloc[index][name])
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(root, seed, tolerance):
    archive = root / 'pre_collision_audit'
    manifest = json.loads((archive / 'manifest.json').read_text())
    correction = json.loads((root / 'metric_correction.json').read_text())
    environment_sha = sha(Path(__file__).with_name('environment.py'))
    assert environment_sha == correction['corrected_environment_sha256']
    audit = dict(seed=seed, passed=False, state_atol=tolerance, clearance_atol=tolerance,
                 group_count=0, episode_count=0,
                 action_count=0, row_differences=0, max_xy_error=0., max_yaw_error=0.,
                 max_clearance_error=0., all_success_unchanged=True,
                 all_steps_unchanged=True, all_actions_unchanged=True,
                 all_saved_states_unchanged=True, checkpoint_hashes_unchanged=True,
                 classifications_exclusive=True,
                 original_environment_sha256=correction['original_environment_sha256'],
                 corrected_environment_sha256=environment_sha,
                 group_input_sha256={}, checkpoint_hashes={}, groups=[])
    groups = sorted((archive / 'models').glob(f'*_seed{seed}/*/update_*/summary.json'))
    assert len(groups) == 34, len(groups)
    config = json.loads((root / 'config.json').read_text())
    env, contacts = ObstacleEnv(horizon=config['horizon']), []
    try:
        for summary_path in groups:
            old_dir = summary_path.parent
            relative = old_dir.relative_to(archive)
            live_dir = root / relative
            summary = json.loads(summary_path.read_text())
            assert int(summary['seed']) == seed
            group_name = str(relative)
            audit['group_input_sha256'][group_name] = {}
            for name in ('episodes.csv', 'trajectories.csv', 'summary.json'):
                old_path = old_dir / name
                key = str(root / relative / name)
                expected = manifest['original_source_sha256'].get(key)
                if expected is None:
                    expected = manifest['original_source_sha256'][str(Path('runs/obstacle_study') / relative / name)]
                assert sha(old_path) == expected, str(old_path)
                audit['group_input_sha256'][group_name][name] = expected
            checkpoint = Path(summary['checkpoint'])
            checkpoint_hash = sha(checkpoint)
            assert checkpoint_hash == summary['checkpoint_sha256'], str(checkpoint)
            audit['checkpoint_hashes'][str(checkpoint)] = dict(expected=checkpoint_hash, before=checkpoint_hash)
            original = pd.read_csv(old_dir / 'episodes.csv')
            traces = pd.read_csv(old_dir / 'trajectories.csv')
            updated, corrected_traces = original.copy(), traces.copy()
            assert set(traces.episode.unique()) == set(range(len(original)))
            for episode, old in original.iterrows():
                trace = traces.loc[traces.episode == episode].sort_values('step')
                assert trace.step.tolist() == list(range(1, len(trace) + 1))
                assert len(trace) == int(old.active_steps)
                scenario = int(old.scenario_id)
                _, info = env.reset(seed=scenario, options=dict(scenario_id=scenario,
                    map_seed=scenario, offset=0., heading=0., side=1))
                for index, point in trace.iterrows():
                    action = np.asarray([point.steer], np.float32)
                    _, _, terminated, truncated, info = env.step(action)
                    xy_error = max(abs(info['x'] - point.x), abs(info['y'] - point.y))
                    yaw_error = abs(float(wrap(info['yaw'] - point.yaw)))
                    clearance_error = abs(info['min_clearance'] - point.clearance)
                    audit['max_xy_error'] = max(audit['max_xy_error'], float(xy_error))
                    audit['max_yaw_error'] = max(audit['max_yaw_error'], float(yaw_error))
                    audit['max_clearance_error'] = max(audit['max_clearance_error'], float(clearance_error))
                    assert xy_error < tolerance and yaw_error < tolerance, (group_name, episode, point.step, xy_error, yaw_error)
                    assert clearance_error < tolerance, (group_name, episode, point.step, clearance_error)
                    assert bool(info['success']) == bool(point.success)
                    assert bool(terminated or truncated) == (int(point.step) == len(trace)), (group_name, episode, point.step)
                    corrected_traces.at[index, 'collision'] = bool(info['collision'])
                    audit['action_count'] += 1
                assert info['steps'] == int(old.active_steps)
                assert bool(info['success']) == bool(old.success)
                assert abs(info['min_clearance'] - old.min_clearance) < tolerance
                collision, boundary = int(info['collision']), int(info['boundary_failure'])
                timeout = int(not info['success'] and not collision and not boundary)
                assert int(info['success']) + collision + boundary + timeout == 1
                assert bool(collision or boundary) == bool(old.collision or old.boundary_failure)
                updated.loc[episode, ['collision', 'boundary_failure', 'timeout']] = collision, boundary, timeout
                contacts.append(dict(group=group_name, episode=int(episode), scenario_id=scenario,
                    repeat=int(old['repeat']), steps=int(info['steps']), success=int(info['success']),
                    original_collision=int(old.collision), original_boundary_failure=int(old.boundary_failure),
                    original_timeout=int(old.timeout), collision=collision, boundary_failure=boundary, timeout=timeout,
                    native_obstacle_contact=bool(info['native_obstacle_contact']),
                    native_other_contact=bool(info['native_other_contact']),
                    body_boundary_violation=bool(info['body_boundary_violation']),
                    planar_overlap=bool(env.clearance()[1]), min_clearance=float(info['min_clearance'])))
                audit['episode_count'] += 1
            # Persist original physical trajectories verbatim in value; only contact labels change.
            invariant_columns = [c for c in traces.columns if c != 'collision']
            pd.testing.assert_frame_equal(traces[invariant_columns], corrected_traces[invariant_columns])
            pd.testing.assert_series_equal(original.success, updated.success)
            pd.testing.assert_series_equal(original.active_steps, updated.active_steps)
            for name in ('collision', 'boundary_failure', 'timeout'):
                summary[name] = float(updated[name].mean())
            summary['environment_sha256'] = environment_sha
            summary['contact_definition'] = correction['definition']
            summary['contact_relabelled_from_saved_actions'] = True
            write_labels(live_dir / 'episodes.csv', old_dir / 'episodes.csv', updated,
                         ('collision', 'boundary_failure', 'timeout'))
            write_labels(live_dir / 'trajectories.csv', old_dir / 'trajectories.csv',
                         corrected_traces, ('collision',))
            write_json(live_dir / 'summary.json', summary)
            # Reading the newly written files also proves serialization preserved controls/states.
            reread = pd.read_csv(live_dir / 'trajectories.csv')
            pd.testing.assert_frame_equal(reread[invariant_columns], traces[invariant_columns], check_exact=True)
            audit['group_count'] += 1
            audit['groups'].append(dict(group=group_name, episodes=len(original), actions=len(traces),
                corrected_episodes_sha256=sha(live_dir / 'episodes.csv'),
                corrected_trajectories_sha256=sha(live_dir / 'trajectories.csv'),
                corrected_summary_sha256=sha(live_dir / 'summary.json')))
            print(f"seed {seed}: {audit['group_count']}/34 groups, {audit['episode_count']} episodes: {group_name}", flush=True)
        for checkpoint, hashes in audit['checkpoint_hashes'].items():
            hashes['after'] = sha(checkpoint)
            assert hashes['before'] == hashes['after'] == hashes['expected']
        assert len(audit['checkpoint_hashes']) == 18
        assert audit['group_count'] == 34 and audit['episode_count'] == 1176
        audit['passed'] = True
    except Exception as error:
        audit['error'] = repr(error)
        raise
    finally:
        env.close()
        write_csv(root / f'contact_relabel_audit_seed{seed}.csv', pd.DataFrame(contacts))
        write_json(root / f'audit_seed{seed}.json', audit)
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--root', type=Path, default=Path('runs/obstacle_study'))
    parser.add_argument('--tolerance', type=float, default=1e-3)
    args = parser.parse_args()
    run(args.root, args.seed, args.tolerance)
