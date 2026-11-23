"""Common optimizer and resumable checkpoints for obstacle-policy comparisons.

The action heads and sampler are reused unchanged from the Y-junction study.
Gaussian/GMM losses are computed by imitation's BC loss calculator. Flow uses
conditional flow matching, with independently fixed probes for learning curves.
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from imitation.algorithms.bc import BehaviorCloningLossCalculator
from flow_study.models import ActionPolicy, ChunkController


def load_episodes(data_root, split, budget=None):
    files = sorted((Path(data_root) / split).glob('*.npz'))
    if budget is not None:
        files = files[:budget]
    if not files:
        raise FileNotFoundError(f'No expert trajectories in {Path(data_root)/split}')
    episodes = []
    for path in files:
        with np.load(path) as data:
            obs_key = next(k for k in ('obs', 'observations', 'obs_student') if k in data)
            act_key = 'acts' if 'acts' in data else 'actions'
            obs, acts = data[obs_key].copy(), data[act_key].copy()
            if len(obs) == len(acts) + 1:
                obs = obs[:-1]
            if acts.ndim == 1:
                acts = acts[:, None]
            assert len(obs) == len(acts) and np.isfinite(obs).all() and np.isfinite(acts).all()
            episodes.append(dict(obs=obs.astype(np.float32), acts=acts.astype(np.float32),
                                 file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 scenario_id=int(data['scenario_id']) if 'scenario_id' in data else int(data['map_seed']),
                                 side=int(data['side']) if 'side' in data else int(data['branch'])))
    if budget is not None:
        assert len(episodes) == budget
    return episodes


def windows(episodes, chunk=10, first_weight=32):
    observations, actions = [], []
    for episode in episodes:
        for index in range(len(episode['acts']) - chunk + 1):
            observations.append(episode['obs'][index])
            actions.append(episode['acts'][index:index+chunk, 0])
        for _ in range(first_weight - 1):
            observations.append(episode['obs'][0])
            actions.append(episode['acts'][:chunk, 0])
    return np.asarray(observations, np.float32), np.asarray(actions, np.float32)


class Loss:
    def __init__(self):
        self.bc = BehaviorCloningLossCalculator(ent_weight=0., l2_weight=0.)

    def __call__(self, policy, obs, acts, generator=None, noise=None, times=None):
        if policy.kind != 'flow':
            return self.bc(policy, obs, acts).loss
        targets = acts / policy.scale
        noise = torch.randn(targets.shape, device=targets.device, generator=generator) if noise is None else noise
        times = torch.rand((len(targets), 1), device=targets.device, generator=generator) if times is None else times
        interpolated = (1-times)*noise + times*targets
        prediction = policy.velocity(policy.normalized(obs), interpolated, times)
        return (prediction - (targets-noise)).square().mean()


def fixed_probe(obs, acts, device, seed, size=1024):
    """Repeatable data/noise/time tuples; does not consume the training RNG."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(obs), size=min(size, len(obs)), replace=False)
    return dict(obs=torch.as_tensor(obs[indices], device=device),
                acts=torch.as_tensor(acts[indices], device=device),
                noise=torch.as_tensor(rng.normal(size=(len(indices), acts.shape[1])).astype(np.float32), device=device),
                times=torch.as_tensor(rng.uniform(size=(len(indices), 1)).astype(np.float32), device=device))


def fit(kind, train_episodes, validation_episodes, seed, folder, checkpoints, config, device='cuda'):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder/'checkpoints'
    destination.mkdir(exist_ok=True)
    x, y = windows(train_episodes, config['chunk'], config['first_window_weight'])
    vx, vy = windows(validation_episodes, config['chunk'], 1)
    initial_x = np.asarray([e['obs'][0] for e in validation_episodes], np.float32)
    initial_y = np.asarray([e['acts'][:config['chunk'], 0] for e in validation_episodes], np.float32)
    initial_x, initial_y = np.repeat(initial_x, 64, axis=0), np.repeat(initial_y, 64, axis=0)
    fingerprint = hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = ActionPolicy(x.shape[1], config['chunk'], kind, width=config['width'],
                          scale=config['action_scale'], nfe=config['nfe']).to(device)
    policy.set_normalization(x)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'])
    criterion = Loss()
    metadata = dict(kind=kind, seed=seed, budget=len(train_episodes), chunk=config['chunk'],
                    observation_dim=x.shape[1], valid_labels=sum(len(e['acts']) for e in train_episodes),
                    distinct_windows=sum(len(e['acts'])-config['chunk']+1 for e in train_episodes),
                    weighted_samples=len(x), first_window_weight=config['first_window_weight'],
                    training_data_sha256=fingerprint, train_sources={e['file']:e['sha256'] for e in train_episodes},
                    validation_sources={e['file']:e['sha256'] for e in validation_episodes},
                    normalization='training_observations_only', parameters=sum(p.numel() for p in policy.parameters()),
                    optimizer='Adam', learning_rate=config['learning_rate'], batch_size=config['batch_size'],
                    gradient_clip=config['gradient_clip'], nfe=config['nfe'], device=device,
                    experiment_config=dict(config),
                    configuration_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
                    library='imitation.BehaviorCloningLossCalculator' if kind!='flow' else 'PyTorch conditional flow matching',
                    loss_name='conditional_flow_matching_MSE' if kind=='flow' else 'negative_log_likelihood',
                    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   [Path(__file__),Path('flow_study/models.py'),Path('obstacle_study/environment.py'),
                                    Path('obstacle_study/data.py'),Path('obstacle_study/config.json')]})
    start = 0
    existing = sorted(destination.glob('update_*.pt'))
    if existing:
        state = torch.load(existing[-1], map_location=device, weights_only=False)
        assert state['metadata']['training_data_sha256'] == fingerprint
        assert state['metadata']['experiment_config'] == config
        policy.load_state_dict(state['state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        start = state['metadata']['update']
        torch.set_rng_state(state['rng_torch'].cpu())
        if torch.cuda.is_available() and state.get('rng_cuda') is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in state['rng_cuda']])
    train_x, train_y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    probes = {'train_probe_loss':fixed_probe(x,y,device,4501+seed),
              'validation_probe_loss':fixed_probe(vx,vy,device,5501+seed),
              'validation_initial_probe_loss':fixed_probe(initial_x,initial_y,device,6501+seed)}
    curve_path = folder/'training_curve.csv'
    curve = pd.read_csv(curve_path).to_dict('records') if curve_path.exists() else []
    started = time.monotonic()
    checkpoints = sorted(set(int(v) for v in checkpoints))
    policy.train()
    for update in range(start+1, max(checkpoints)+1):
        indices = torch.randint(len(x), (config['batch_size'],), device=device)
        loss = criterion(policy, train_x[indices], train_y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), config['gradient_clip'])
        optimizer.step()
        if update % config['log_every'] == 0 or update in checkpoints:
            row = dict(update=update, training_loss=float(loss.detach().cpu()),
                       elapsed_seconds=time.monotonic()-started)
            if update in checkpoints:
                with torch.no_grad():
                    row.update({name:float(criterion(policy, **probe).cpu()) for name,probe in probes.items()})
            curve.append(row)
        if update in checkpoints:
            stamp = dict(metadata, update=update, training_seconds=time.monotonic()-started)
            state = dict(config=policy.config, state_dict=policy.state_dict(), metadata=stamp,
                         optimizer=optimizer.state_dict(), rng_torch=torch.get_rng_state(),
                         rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            torch.save(state, destination/f'update_{update:06d}.pt')
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            (folder/'metadata.json').write_text(json.dumps(stamp,indent=2))
            print(f'CHECKPOINT {kind} n={len(train_episodes)} seed={seed} update={update} '
                  f'train={row["train_probe_loss"]:.5f} validation={row["validation_probe_loss"]:.5f}',flush=True)
    return policy
