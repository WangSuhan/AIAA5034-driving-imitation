"""Run fixed-budget obstacle models and a controlled optimization-duration sweep."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from obstacle_study.models import fit, load_episodes
from obstacle_study.evaluate import evaluate_checkpoint


def summarize(root):
    root=Path(root)
    episode_files=sorted(root.glob('models/*/*/update_*_*/episodes.csv'))
    if episode_files:
        pd.concat([pd.read_csv(p) for p in episode_files],ignore_index=True).to_csv(root/'episode_results.csv',index=False)
    summaries=[json.loads(p.read_text()) for p in sorted(root.glob('models/*/*/update_*_*/summary.json'))]
    if summaries:
        pd.DataFrame(summaries).to_csv(root/'seed_metrics.csv',index=False)
    curves=[]
    for path in sorted(root.glob('models/*/training_curve.csv')):
        metadata=json.loads((path.parent/'metadata.json').read_text())
        frame=pd.read_csv(path)
        for key in ['kind','budget','seed','chunk','valid_labels','distinct_windows','weighted_samples']:
            frame[key]=metadata[key]
        curves.append(frame)
    if curves:
        pd.concat(curves,ignore_index=True).to_csv(root/'learning_curves.csv',index=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='runs/obstacle_study')
    parser.add_argument('--config',default='obstacle_study/config.json')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--kinds',nargs='+',default=None)
    parser.add_argument('--budgets',nargs='+',type=int,default=None)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--train-only',action='store_true')
    parser.add_argument('--eval-only',action='store_true')
    parser.add_argument('--max-updates',type=int)
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args()
    root=Path(args.root)
    root.mkdir(parents=True,exist_ok=True)
    if args.summarize_only:
        summarize(root)
        return
    torch.set_num_threads(2)
    config=json.loads(Path(args.config).read_text())
    frozen=root/'config.json'
    if frozen.exists():
        assert json.loads(frozen.read_text())==config,'Frozen experiment config changed'
    else:
        frozen.write_text(json.dumps(config,indent=2))
    kinds=args.kinds or config['kinds']
    budgets=args.budgets or config['budgets']
    check_path=root/'data'/'checks.json'
    if not check_path.exists() or not json.loads(check_path.read_text()).get('passed',False):
        raise RuntimeError('Verified expert data and passed data/checks.json are required before training/evaluation')
    validation=load_episodes(root/'data','validation')
    for budget in budgets:
        train=load_episodes(root/'data','train',budget)
        assert not ({e['scenario_id'] for e in train}&{e['scenario_id'] for e in validation})
        for kind in kinds:
            folder=root/'models'/f'{kind}_k{config["chunk"]}_n{budget}_seed{args.seed}'
            checkpoints=config['extended_checkpoints'] if budget==max(config['budgets']) else [config['default_updates']]
            if args.max_updates:
                checkpoints=sorted(set([x for x in checkpoints if x<=args.max_updates]+[args.max_updates]))
            if not args.eval_only:
                fit(kind,train,validation,args.seed,folder,checkpoints,config,args.device)
            if not args.train_only:
                for update in checkpoints:
                    checkpoint=folder/'checkpoints'/f'update_{update:06d}.pt'
                    if not checkpoint.exists():
                        continue
                    evaluate_checkpoint(checkpoint,folder/'validation'/f'update_{update:06d}_fixed',
                                        config,'validation',data_root=root/'data')
                    test_updates=[config['default_updates'],max(config['extended_checkpoints'])]
                    if update in test_updates:
                        evaluate_checkpoint(checkpoint,folder/'test'/f'update_{update:06d}_fixed',
                                            config,'test',data_root=root/'data')
                        if budget==max(config['budgets']) and kind in ['gmm','flow']:
                            evaluate_checkpoint(checkpoint,folder/'test'/f'update_{update:06d}_fresh',
                                                config,'test',fresh=True,data_root=root/'data')
    summarize(root)
    manifest=dict(protocol=config['protocol'],seed=args.seed,device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [Path(__file__),Path('obstacle_study/models.py'),Path('obstacle_study/evaluate.py'),Path(args.config)]},
        test_checkpoint_selection='fixed 8000 and 100000 updates; no test-based selection',
        validation_checkpoints=config['extended_checkpoints'])
    (root/f'run_seed{args.seed}.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
