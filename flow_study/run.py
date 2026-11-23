"""Resumeable experiment runner for one or more GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml


def assign_gpu_jobs(config, gpu_ids):
    """Distribute every configured training seed without dropping queued work."""
    gpu_ids = [str(gpu).strip() for gpu in gpu_ids]
    if not gpu_ids or any(not gpu for gpu in gpu_ids):
        raise ValueError('Provide at least one non-empty GPU identifier')
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError('GPU identifiers must be unique')
    jobs = [(seed, False) for seed in config['seeds']]
    jobs.extend((seed, True) for seed in config.get('additional_multimodal_seeds', []))
    if not jobs:
        raise ValueError('No training seeds are configured')
    queues = [[] for _ in gpu_ids]
    for index, job in enumerate(jobs):
        queues[index % len(gpu_ids)].append(job)
    return [(gpu, jobs) for gpu, jobs in zip(gpu_ids, queues) if jobs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='runs/flow_study')
    p.add_argument('--gpus', default='0',
                   help='Comma-separated GPU identifiers, for example 0 or 0,1')
    a = p.parse_args()
    root = Path(a.root)
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path('flow_study/config.yaml').read_text())
    frozen = root / 'config.yaml'
    if frozen.exists():
        assert yaml.safe_load(frozen.read_text()) == cfg, 'Frozen configuration changed'
    else:
        frozen.write_text(yaml.safe_dump(cfg, sort_keys=False))
        files = ['flow_study/models.py', 'flow_study/environment.py', 'flow_study/data.py',
                 'flow_study/evaluation.py', 'flow_study/worker.py', 'lane_env.py', 'y_fork.py',
                 'runs/ppo_expert/expert.zip']
        manifest = dict(protocol=cfg['protocol'], frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            sources={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
            validation_decisions=['8000 updates for every free-task family',
                '32x first-window weight for every free-task family; no extra expert labels',
                'GMM normalized log standard deviation floor -5',
                'Validation maps 700/701 only; no test-based checkpoint selection'],
            expected_supervised_models=132, expected_dagger_pairs=9)
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    queues = assign_gpu_jobs(cfg, a.gpus.split(','))

    def queue(gpu, jobs):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu, SDL_VIDEODRIVER='dummy',
                   MPLCONFIGDIR=str(Path('.runtime/matplotlib').resolve()),
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
        for seed, extra in jobs:
            for module in (['worker'] if extra else ['worker', 'dagger_worker']):
                command = [sys.executable, '-m', f'flow_study.{module}', '--root', str(root),
                           '--config', str(frozen), '--seed', str(seed)]
                if extra:
                    command.append('--extra')
                log = root / 'logs' / f'{module}_seed{seed}.log'
                print(f'START gpu={gpu} module={module} seed={seed}', flush=True)
                with log.open('a') as output:
                    result = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{module} seed={seed} failed; see {log}')
                print(f'DONE gpu={gpu} module={module} seed={seed}', flush=True)
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        futures = [pool.submit(queue, gpu, jobs) for gpu, jobs in queues]
        for future in futures:
            future.result()
    print('TRAINING_MATRIX_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
