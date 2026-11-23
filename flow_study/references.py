"""Evaluate the frozen PPO and every existing GAIL checkpoint on the new test split."""
import argparse
import hashlib
import json
from pathlib import Path


def baseline_checkpoint(root, budget, seed):
    """Find baseline policies from either the parallel or sequential runner."""
    root = Path(root)
    name = f'gail_n{budget}_seed{seed}'
    candidates = [root / f'seed_{seed}' / name / 'policy.zip',
                  root / name / 'policy.zip']
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        'Baseline GAIL checkpoint not found. Checked: '
        + ', '.join(str(candidate) for candidate in candidates))


def teacher_training_steps(checkpoint):
    """Read the exported teacher's training budget from its quality-gate record."""
    validation = Path(checkpoint).parent / 'validation.json'
    metadata = json.loads(validation.read_text())
    if metadata.get('quality_gate_passed') is not True:
        raise ValueError(f'Teacher quality gate has not passed: {validation}')
    steps = metadata.get('training_steps')
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f'Invalid teacher training_steps in {validation}: {steps!r}')
    return steps


def main():
    import numpy as np
    import torch
    import yaml
    from stable_baselines3 import PPO
    from flow_study.data import load_episodes
    from flow_study.evaluation import evaluate

    p = argparse.ArgumentParser()
    p.add_argument('--root', default='runs/flow_study')
    a = p.parse_args()
    torch.set_num_threads(2)
    root = Path(a.root)
    cfg = yaml.safe_load((root / 'config.yaml').read_text())
    teacher = Path('runs/ppo_expert/expert.zip')
    jobs = [('ppo', 8, 0, teacher_training_steps(teacher), teacher)]
    for n in cfg['budgets']:
        for seed in cfg['seeds']:
            jobs.append(('gail', n, seed, 32768,
                         baseline_checkpoint('runs/baseline', n, seed)))
            for step in [98304, 163840, 229376, 294912]:
                jobs.append(('gail', n, seed, step,
                    Path(f'runs/gail_continued/gail_n{n}_seed{seed}/checkpoints/step_{step:09d}/policy.zip')))
    for kind, n, seed, step, source in jobs:
        folder = root / 'references' / f'{kind}_n{n}_seed{seed}_step{step}'
        if (folder / 'metadata.json').exists() and (folder / 'evaluation.csv').exists():
            continue
        policy = PPO.load(source, device='cpu').policy
        reference = np.concatenate([e['obs'] for e in load_episodes(root, 'goal', n)])
        df = evaluate(policy, cfg, folder, 'goal', seed, reference=reference,
                      stress=kind == 'ppo' or step == 294912)
        meta = dict(kind=kind, budget=n, seed=seed, environment_steps=step,
                    source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    checkpoint_retrained=False, valid_expert_labels=len(reference),
                    extra_expert_queries=0, parameters=sum(v.numel() for v in policy.parameters()),
                    actor_architecture=str(policy.net_arch), fixed_horizon_includes_absorbing_steps=True)
        (folder / 'metadata.json').write_text(json.dumps(meta, indent=2))
        print(f'REFERENCE {kind} n={n} seed={seed} step={step} success={df.success.mean():.3f}', flush=True)
    print('REFERENCES_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
