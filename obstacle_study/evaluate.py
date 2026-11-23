"""Closed-loop obstacle evaluation; no expert is consulted by student policies."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from obstacle_study.models import ActionPolicy, ChunkController, load_episodes


def value(info, *keys, default=None):
    return next((info[k] for k in keys if k in info), default)


def evaluate_checkpoint(checkpoint, folder, config, split='validation', fresh=False,
                        data_root='runs/obstacle_study/data', save_traces=True):
    from obstacle_study.environment import ObstacleEnv
    checkpoint, folder = Path(checkpoint), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    output = folder/'episodes.csv'
    summary_path = folder/'summary.json'
    if output.exists() and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        actual_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if previous.get('checkpoint_sha256') != actual_sha256:
            raise RuntimeError(f'Stale evaluation checkpoint: {folder}')
        return pd.read_csv(output)
    policy, meta = ActionPolicy.load_checkpoint(checkpoint, device='cpu')
    maps = config[f'{split}_maps']
    repeats = config[f'{split}_repeats']
    rows, trajectories = [], []
    env = ObstacleEnv(horizon=config['horizon'])
    common = dict(kind=meta['kind'],budget=meta['budget'],seed=meta['seed'],update=meta['update'],
                  split=split,noise_mode='fresh' if fresh else 'fixed')
    try:
        for scenario_id in maps:
            for repeat in range(repeats):
                episode = len(rows)
                obs, info = env.reset(seed=scenario_id, options=dict(scenario_id=scenario_id,
                                                                   map_seed=scenario_id,offset=0.,heading=0.,side=1))
                latent_seed = meta['seed']*1000003 + scenario_id*101 + repeat*13
                controller = ChunkController(policy,latent_seed,execute=config['execute'],fresh=fresh)
                minimum, speeds = np.inf, []
                for step in range(config['horizon']):
                    action = controller.action(obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    clearance = float(value(info,'clearance_m','clearance','min_clearance',default=np.nan))
                    minimum = min(minimum,clearance) if np.isfinite(clearance) else minimum
                    speeds.append(float(value(info,'speed_mps','speed',default=np.nan)))
                    success = bool(value(info,'success','arrived',default=False))
                    collision = bool(value(info,'collision','crash',default=False))
                    boundary = bool(value(info,'boundary_failure','out_of_road',default=False))
                    if save_traces:
                        trajectories.append(dict(episode=episode,scenario_id=scenario_id,repeat=repeat,
                            step=step+1,time=(step+1)*.1,x=float(info['x']),y=float(info['y']),
                            yaw=float(info['yaw']),steer=float(action[0]),speed_mps=speeds[-1],
                            phase=value(info,'phase',default='unknown'),clearance=clearance,
                            collision=collision,success=success))
                    if terminated or truncated or success or bool(value(info,'failed',default=False)):
                        break
                timeout = not success and not collision and not boundary
                rows.append(dict(**common,scenario_id=scenario_id,repeat=repeat,condition='centered',
                    success=int(success),collision=int(collision),boundary_failure=int(boundary),timeout=int(timeout),
                    failure_phase='none' if success else value(info,'phase',default='unknown'),
                    side_at_pass=value(info,'side_at_pass','exit_side',default=0),active_steps=step+1,
                    min_clearance=minimum,goal_lateral_error=abs(float(info['y'])),mean_speed=float(np.nanmean(speeds))))
    finally:
        env.close()
    frame = pd.DataFrame(rows)
    frame.to_csv(output,index=False)
    if save_traces:
        pd.DataFrame(trajectories).to_csv(folder/'trajectories.csv',index=False)
    both = []
    for _, group in frame.groupby('scenario_id'):
        sides = set(group[group.success==1].side_at_pass)
        both.append((-1 in sides or 'left' in sides) and (1 in sides or 'right' in sides))
    summary = dict(**common,episodes=len(frame),maps=len(maps),latent_trials_per_map=repeats,
        gaussian_repeated_means_are_not_independent=policy.kind=='gaussian',
        success=float(frame.success.mean()),collision=float(frame.collision.mean()),
        boundary_failure=float(frame.boundary_failure.mean()),timeout=float(frame.timeout.mean()),
        min_clearance_mean=float(frame.min_clearance.mean()),maps_with_both_safe_sides=float(np.mean(both)),
        checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        student_queries_expert=False)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    if not fresh:
        density(policy,data_root,split,maps[0],folder,config['density_samples'])
    print(f'EVALUATED {common} success={summary["success"]:.3f} collision={summary["collision"]:.3f}',flush=True)
    return frame


def density(policy,data_root,split,scenario_id,folder,samples=512):
    episodes = [e for e in load_episodes(data_root,split) if e['scenario_id']==scenario_id]
    assert len(episodes)==2
    episodes.sort(key=lambda e:e['side'])
    np.testing.assert_allclose(episodes[0]['obs'][0],episodes[1]['obs'][0],atol=1e-6,rtol=0)
    obs = episodes[0]['obs'][0]
    prototypes = np.asarray([e['acts'][:policy.chunk,0] for e in episodes])
    rng = np.random.default_rng(4242)
    plans = policy.sample_chunks(np.repeat(obs[None],samples,axis=0),
        noise=rng.normal(size=(samples,policy.chunk)).astype(np.float32),
        uniform=rng.uniform(size=samples).astype(np.float32),deterministic=policy.kind=='gaussian').cpu().numpy()
    mean,difference = prototypes.mean(0),(prototypes[0]-prototypes[1])/2
    norm = float(difference@difference)
    assert norm>1e-10,'Expert action prototypes are indistinguishable at selected initial state'
    projection = (plans-mean)@difference/norm
    np.savez_compressed(Path(folder)/'action_density.npz',plans=plans,projection=projection,
                        prototypes=prototypes,observation=obs)
    (Path(folder)/'action_density.json').write_text(json.dumps(dict(scenario_id=scenario_id,
        samples=samples,between_modes_fraction=float((abs(projection)<.25).mean()),
        prototype_separation_l2=float(np.linalg.norm(prototypes[0]-prototypes[1])),
        projection='Expert prototypes map to +1/-1; abs(q)<.25 defines between-mode predictions',
        gaussian_samples_are_repeated_deterministic_mean=policy.kind=='gaussian'),indent=2))
