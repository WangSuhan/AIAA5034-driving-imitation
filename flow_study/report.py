"""Build seed-level tables, scientific plots and a Chinese experiment report."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from flow_study.references import teacher_training_steps


COLORS = dict(gaussian='#e39c24', gmm='#6c5bb7', flow='#188b91', dagger='#d35c5c',
              matched_bc='#5b83bd', gail='#8c68a6', ppo='#333333')
LABELS = dict(gaussian='Gaussian BC', gmm='GMM BC', flow='Flow BC', dagger='DAgger',
              matched_bc='Label-matched BC', gail='GAIL', ppo='PPO expert')


def summarize_episode_file(file, meta, sampling='persistent'):
    df = pd.read_csv(file)
    rows = []
    for condition, group in df.groupby('condition'):
        result = dict(meta, condition=condition, sampling=sampling, episodes=len(group))
        for metric in ['success', 'lateral_mae', 'max_lateral', 'recovery_success',
                       'state_ood_fraction', 'branch_switches', 'inference_median_ms', 'inference_p95_ms']:
            result[metric] = group[metric].mean()
        for phase in ['approach', 'fork_curve', 'exit_straight', 'timeout']:
            result['failure_' + phase] = (group.failure_phase == phase).mean()
        reached = group[group.reached_fork == 1]
        result['fork_failure_given_reached_fork'] = (reached.failure_phase == 'fork_curve').mean()
        result['reached_fork_fraction'] = group.reached_fork.mean()
        result['recovery_seconds_given_recovered'] = group.loc[group.recovery_success == 1, 'recovery_seconds'].mean()
        good = group[group.success == 1]
        result['left_success_fraction'] = ((group.success == 1) & (group.exit_branch == 0)).mean()
        result['right_success_fraction'] = ((group.success == 1) & (group.exit_branch == 1)).mean()
        result['left_given_success'] = (good.exit_branch == 0).mean()
        pp = np.array([(good.exit_branch == b).mean() for b in [0, 1]])
        result['exit_entropy_given_success'] = float(-(pp[pp > 0] * np.log2(pp[pp > 0])).sum()) if len(good) else np.nan
        both, entropies = [], []
        for _, same_map in group.groupby('map_seed'):
            successful=same_map[same_map.success==1]
            both.append(set(successful.exit_branch)=={0,1})
            if len(successful):
                p=np.array([(successful.exit_branch==b).mean() for b in [0,1]])
                entropies.append(float(-(p[p>0]*np.log2(p[p>0])).sum()))
        result['maps_with_both_safe_exits_fraction']=float(np.mean(both))
        result['within_map_exit_entropy_given_success']=float(np.mean(entropies)) if entropies else np.nan
        rows.append(result)
    return rows


def collect(root):
    rows = []
    for path in sorted((root / 'models').glob('*/metadata.json')):
        meta = json.loads(path.read_text())
        density = path.parent / 'action_density.json'
        if density.exists():
            meta.update(json.loads(density.read_text()))
        if (path.parent / 'evaluation.csv').exists():
            rows.extend(summarize_episode_file(path.parent / 'evaluation.csv', meta))
        fresh = path.parent / 'fresh_noise' / 'evaluation.csv'
        if fresh.exists():
            rows.extend(summarize_episode_file(fresh, meta, 'fresh'))
    for path in sorted((root / 'dagger').glob('n*_seed*/complete.json')):
        info = json.loads(path.read_text())
        curve = json.loads((path.parent / 'curve.json').read_text())
        for point in curve:
            for kind, directory in [('dagger', path.parent), ('matched_bc', path.parent / 'matched_bc')]:
                meta = dict(kind=kind, task='goal', regime='clean', chunk=1, seed=info['seed'], budget=info['budget'],
                            valid_expert_labels=point['labels'], extra_queries=point['extra_queries'],
                            environment_steps=point['environment_steps'] if kind == 'dagger' else np.nan,
                            round=point['round'], updates=point['updates'])
                rows.extend(summarize_episode_file(directory / f"round_{point['round']}" / 'evaluation.csv', meta))
    for path in sorted((root / 'references').glob('*/metadata.json')):
        meta = dict(json.loads(path.read_text()), task='goal', regime='clean', chunk=1)
        rows.extend(summarize_episode_file(path.parent / 'evaluation.csv', meta))
    return pd.DataFrame(rows)


def aggregate(df, keys, metrics):
    if df.empty:
        return pd.DataFrame()
    return df.groupby(keys, dropna=False)[metrics].agg(['mean', 'std', 'count'])


def lineplot(ax, df, x, y, label, color, linestyle='-'):
    if df.empty:
        return
    grouped = df.groupby(x)[y].agg(['mean', 'std'])
    xx, yy = grouped.index.to_numpy(float), grouped['mean'].to_numpy(float)
    ss = grouped['std'].fillna(0).to_numpy(float)
    ax.plot(xx, yy, 'o', linestyle=linestyle, label=label, color=color, markersize=4)
    ax.fill_between(xx, np.clip(yy-ss, 0, 1), np.clip(yy+ss, 0, 1), alpha=.14, color=color)


def savefig(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + '.png'), dpi=180)
    fig.savefig(folder / (name + '.pdf'))
    plt.close(fig)


def plots(root, rows):
    folder = root / 'figures'
    folder.mkdir(exist_ok=True)
    free = rows[(rows.task == 'free') & (rows.sampling == 'persistent')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, chunk in zip(axes, [1, 10]):
        for kind in ['gaussian', 'gmm', 'flow']:
            df = free[(free.kind == kind) & (free.chunk == chunk)]
            lineplot(ax, df, 'budget', 'success', LABELS[kind], COLORS[kind])
        ax.set(title=f'Two valid exits, action horizon {chunk}', xlabel='Expert trajectories', ylim=(-.03, 1.03))
        ax.set_xticks([2,4,8]); ax.grid(alpha=.2)
    axes[0].set_ylabel('Safe exit success (seed mean ± SD)'); axes[1].legend()
    savefig(fig, folder, 'free_success')
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    bins = np.linspace(-2.5, 2.5, 71)
    for ax, kind in zip(axes, ['gaussian', 'gmm', 'flow']):
        for seed in range(5):
            path = root / 'models' / f'free_clean_{kind}_k10_n8_seed{seed}' / 'action_density.npz'
            if not path.exists():
                continue
            with np.load(path) as data:
                ax.hist(data['projection'], bins=bins, density=True, histtype='step', alpha=.6, label=f'Seed {seed}')
        ax.axvline(-1, color='k', linestyle=':', linewidth=1)
        ax.axvline(1, color='k', linestyle=':', linewidth=1)
        ax.axvspan(-.25,.25, color='grey', alpha=.15)
        ax.set(title=LABELS[kind], xlabel='Action-chunk projection (expert modes ±1)', xlim=(-2.5, 2.5))
    axes[0].set_ylabel('Density'); axes[-1].legend(fontsize=7)
    savefig(fig, folder, 'action_modes')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, kind in zip(axes, ['gaussian','gmm','flow']):
        path = root/'models'/f'free_clean_{kind}_k10_n8_seed0'/'traces.csv'
        if path.exists():
            traces = pd.read_csv(path)
            traces = traces[traces.map_seed == 1100]
            for _, group in traces.groupby('episode'):
                ax.plot(group.x, group.y, color=COLORS[kind], alpha=.35, linewidth=1)
                if group.iloc[-1].failed:
                    ax.plot(group.x.iloc[-1], group.y.iloc[-1], 'x', color='crimson', markersize=5)
        for branch in [0,1]:
            with np.load(root/'data/free/test'/f'map1100_branch{branch}.npz') as d:
                ax.plot(d['xy_yaw'][:,0], d['xy_yaw'][:,1], 'k--', linewidth=1)
        ax.set(title=f'{LABELS[kind]}, seed 0', xlabel='x (m)'); ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.2)
    axes[0].set_ylabel('y (m)'); fig.suptitle('All 12 latent trials on fixed test map 1100; crosses mark failure')
    savefig(fig, folder, 'free_trajectories')
    goal = rows[(rows.task == 'goal') & rows.kind.isin(['gaussian','flow'])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for i, chunk in enumerate([1,10]):
        for ax, cond in zip(axes[i], ['centered','off_center','stress']):
            for kind in ['gaussian','flow']:
                for regime in ['clean','mixed']:
                    df = goal[(goal.chunk == chunk) & (goal.condition == cond) & (goal.kind == kind) & (goal.regime == regime)]
                    lineplot(ax, df, 'budget','success', f'{LABELS[kind]}, {regime}', COLORS[kind], '-' if regime == 'clean' else '--')
            ax.set(title=f'{cond}, horizon {chunk}', xlabel='Expert trajectories', ylim=(-.03,1.03)); ax.set_xticks([2,4,8]); ax.grid(alpha=.2)
        axes[i,0].set_ylabel('Success (seed mean ± SD)')
    axes[0,-1].legend(fontsize=7)
    savefig(fig, folder, 'goal_recovery')
    cost = rows[rows.kind.isin(['dagger','matched_bc']) & (rows.condition == 'off_center')]
    fig, axes = plt.subplots(1,3,figsize=(13,3.8),sharey=True)
    for ax, budget in zip(axes, [2,4,8]):
        for kind in ['dagger','matched_bc']:
            df = cost[(cost.budget == budget) & (cost.kind == kind)]
            if df.empty: continue
            grouped = df.groupby('round').agg(labels=('valid_expert_labels','mean'), mean=('success','mean'), std=('success','std'))
            ax.errorbar(grouped.labels, grouped['mean'], yerr=grouped['std'].fillna(0), label=LABELS[kind], color=COLORS[kind], marker='o', markersize=4)
        ax.set(title=f'Initial demonstrations: {budget}', xlabel='Total valid expert labels', ylim=(-.1,1.1)); ax.grid(alpha=.2)
    axes[0].set_ylabel('Off-center success (seed mean ± SD)'); axes[-1].legend(fontsize=8)
    savefig(fig, folder, 'dagger_label_cost')
    gail = rows[(rows.kind == 'gail') & (rows.condition == 'off_center')]
    fig, axes = plt.subplots(1,3,figsize=(13,3.8),sharey=True)
    for ax, budget in zip(axes, [2,4,8]):
        df = gail[gail.budget == budget]
        for seed, group in df.groupby('seed'):
            group = group.sort_values('environment_steps')
            ax.plot(group.environment_steps, group.success, color=COLORS['gail'], alpha=.35, linewidth=1)
        lineplot(ax, df, 'environment_steps','success','GAIL mean ± SD',COLORS['gail'])
        ax.set(title=f'{budget} expert trajectories',xlabel='Training environment steps',ylim=(-.03,1.03)); ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0)); ax.grid(alpha=.2)
    axes[0].set_ylabel('Off-center success'); axes[-1].legend(fontsize=8)
    savefig(fig, folder, 'gail_learning')
    # Training-batch discriminator accuracy is a diagnostic, never a driving score.
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
    diagnostics=[]
    for ax,budget in zip(axes,[2,4,8]):
        source=Path(f'runs/gail_continued/gail_n{budget}_seed0/training_from_32768/raw/disc/progress.csv')
        if source.exists():
            raw=pd.read_csv(source)
            disc=raw.groupby('raw/disc/global_step')['raw/disc/disc_acc'].mean()
            ax.plot(disc.index.to_numpy()*1024,disc.rolling(8,min_periods=1).mean(),label='Discriminator train accuracy (smoothed)',color='#888888')
            for step,accuracy in disc.items():
                diagnostics.append(dict(budget=budget,seed=0,environment_steps=int(step*1024),discriminator_training_accuracy=accuracy))
        performance=gail[(gail.budget==budget)&(gail.seed==0)].sort_values('environment_steps')
        ax.plot(performance.environment_steps,performance.success,'o-',color=COLORS['gail'],label='Actual off-center test success')
        ax.set(title=f'{budget} demonstrations, seed 0',xlabel='Training environment steps',ylim=(-.03,1.03));ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0));ax.grid(alpha=.2)
    axes[0].set_ylabel('Accuracy or success fraction');axes[-1].legend(fontsize=6)
    savefig(fig,folder,'gail_discriminator')
    pd.DataFrame(diagnostics).to_csv(root/'gail_discriminator_diagnostic.csv',index=False)
    main = main_comparison(rows)
    fig, axes = plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax, condition in zip(axes,['centered','off_center','stress']):
        for kind in ['gaussian','flow','dagger','gail']:
            df=main[(main.kind==kind)&(main.condition==condition)]
            lineplot(ax,df,'budget','success',LABELS[kind],COLORS[kind])
        ax.set(title=condition,xlabel='Initial expert trajectories',ylim=(-.03,1.03));ax.set_xticks([2,4,8]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Goal-conditioned success (seed mean ± SD)'); axes[-1].legend(fontsize=8)
    savefig(fig,folder,'main_comparison')
    # Failure location is a per-rollout probability, retaining pre-fork failures.
    fig, axes = plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax, condition in zip(axes,['centered','off_center','stress']):
        xx=np.arange(4); bottom=np.zeros(4)
        for phase,color in [('approach','#bcbcbc'),('fork_curve','#d35c5c'),('exit_straight','#5796b0'),('timeout','#7d6aa2')]:
            vals=[]
            for kind in ['gaussian','flow','dagger','gail']:
                vals.append(main[(main.kind==kind)&(main.budget==8)&(main.condition==condition)]['failure_'+phase].mean())
            vals=np.array(vals)
            ax.bar(xx,vals,bottom=bottom,label=phase,color=color);bottom+=vals
        ax.set_xticks(xx, ['BC','Flow','DAgger','GAIL'],rotation=15);ax.set(title=condition,ylim=(0,1.03))
    axes[0].set_ylabel('Failure fraction of all episodes (8 demos)');axes[-1].legend(fontsize=7)
    savefig(fig,folder,'failure_location')
    # All clean groups below use the same initial clean-demo reference per budget.
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    comparisons=[('gaussian',1,'BC K=1'),('flow',1,'Flow K=1'),('flow',10,'Flow K=10'),('dagger',1,'DAgger'),('gail',1,'GAIL')]
    for kind,chunk,label in comparisons:
        df=rows[(rows.task=='goal')&(rows.kind==kind)&(rows.chunk==chunk)&(rows.regime=='clean')&(rows.condition=='off_center')]
        if kind=='dagger':df=df[df['round']==5]
        if kind=='gail':df=df[df.environment_steps==294912]
        style='--' if chunk==10 else '-'
        lineplot(axes[0],df,'budget','state_ood_fraction',label,COLORS[kind],style)
        lineplot(axes[1],df,'budget','recovery_success',label,COLORS[kind],style)
    for ax,title in zip(axes,['Fraction outside initial-demo local state support','Stable recovery within 150 steps']):
        ax.set(title=title,xlabel='Initial expert trajectories',ylim=(-.03,1.03));ax.set_xticks([2,4,8]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Off-center fraction (seed mean ± SD)');axes[1].legend(fontsize=8)
    savefig(fig,folder,'state_shift_recovery')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    examples=[('gaussian',root/'models/goal_clean_gaussian_k1_n2_seed0/traces.csv','BC K=1'),
              ('flow',root/'models/goal_clean_flow_k10_n2_seed0/traces.csv','Flow K=10'),
              ('dagger',root/'dagger/n2_seed0/round_5/traces.csv','DAgger'),
              ('gail',root/'references/gail_n2_seed0_step294912/traces.csv','GAIL')]
    for kind,path,label in examples:
        if not path.exists():continue
        trace=pd.read_csv(path)
        trace=trace[(trace.map_seed==1100)&(trace.branch==0)&(trace.condition=='off_center')&(trace.offset==.8)]
        for ax,metric in zip(axes,['lateral_m','heading_rad']):
            ax.plot(trace.time,trace[metric],label=label,color=COLORS[kind])
            if len(trace) and trace.iloc[-1].failed:ax.plot(trace.time.iloc[-1],trace[metric].iloc[-1],'x',color=COLORS[kind])
            ax.grid(alpha=.2);ax.set_xlabel('Time (s)')
    axes[0].set_ylabel('Lateral error (m)');axes[1].set_ylabel('Heading error (rad)');axes[1].legend(fontsize=8)
    fig.suptitle('Fixed example: 2 demos, seed 0, map 1100, branch 0, +0.8 m; x = failure')
    savefig(fig,folder,'error_evolution')
    # State coverage at equal expert-label cost, deterministic preselected n=2, seed=0.
    folder_d=root/'dagger/n2_seed0'
    if (folder_d/'complete.json').exists():
        with np.load(folder_d/'round_5/labelled_states.npz') as data: dd=data['obs']
        with np.load(folder_d/'matched_clean_labels.npz') as data: cc=data['obs']
        from flow_study.data import load_episodes
        cc=np.concatenate([np.concatenate([e['obs'] for e in load_episodes(root,'goal',2)]),cc])
        fig,ax=plt.subplots(figsize=(6,4))
        ax.scatter(cc[:,0]*2,cc[:,1]*np.pi,s=5,alpha=.25,label='Matched BC training labels',color=COLORS['matched_bc'])
        ax.scatter(dd[:,0]*2,dd[:,1]*np.pi,s=5,alpha=.25,label='DAgger training labels',color=COLORS['dagger'])
        ax.set(xlabel='Lateral error (m)',ylabel='Heading error (rad)',title='State coverage, initial 2 demos, seed 0');ax.legend();ax.grid(alpha=.2)
        savefig(fig,folder,'label_state_coverage')


def main_comparison(rows):
    return rows[((rows.kind.isin(['gaussian','flow'])) & (rows.task=='goal') & (rows.chunk==1) & (rows.regime=='clean')) |
                ((rows.kind=='dagger') & (rows['round']==5)) |
                ((rows.kind=='gail') & (rows.environment_steps==294912))].copy()


def markdown_table(df, keys, metric='success', percent=True):
    if df.empty: return '*暂无结果。*'
    values=df.groupby(keys)[metric].agg(['mean','std','count']).reset_index()
    header='| '+' | '.join(keys+['均值 ± 种子标准差','种子数'])+' |\n'
    header+='|'+'---|'*(len(keys)+2)+'\n'
    for _,r in values.iterrows():
        factor=100 if percent else 1
        value=f"{r['mean']*factor:.1f} ± {0 if pd.isna(r['std']) else r['std']*factor:.1f}"+('%' if percent else '')
        header+='| '+' | '.join([str(r[k]) for k in keys]+[value,str(int(r['count']))])+' |\n'
    return header


def audit(root, rows):
    cfg=yaml.safe_load((root/'config.yaml').read_text())
    models=list((root/'models').glob('*/metadata.json'))
    groups={}
    artifacts=[]
    import torch
    from flow_study.models import ActionPolicy
    for p in models:
        m=json.loads(p.read_text())
        key=(m['task'],m['regime'],m['budget'],m['chunk'],m['seed'])
        groups.setdefault(key,set()).add(m['training_data_sha256'])
        good=False
        evaluation=p.parent/'evaluation.csv'
        if evaluation.exists():
            df=pd.read_csv(evaluation)
            checkpoint,_=ActionPolicy.load_checkpoint(p.parent/'policy.pt')
            expected=60 if m['task']=='free' else 50
            good=(len(df)==expected and set(df.map_seed)==set(cfg['test_maps'])
                  and df.success.isin([0,1]).all()
                  and checkpoint.config['obs_dim']==(24 if m['task']=='free' else 12)
                  and m['updates']==cfg['free_updates' if m['task']=='free' else 'goal_updates']
                  and m['padding_excluded']
                  and all(torch.isfinite(v).all().item() for v in checkpoint.state_dict().values())
                  and (p.parent/'traces.csv').exists())
        artifacts.append(dict(id=m['id'],passed=bool(good)))
    same=all(len(s)==1 for s in groups.values())
    completed=list((root/'dagger').glob('n*_seed*/complete.json'))
    controls=[json.loads(p.read_text()) for p in completed]
    # Compare serialized warm starts once all corresponding supervised models exist.
    warm=[]
    matched_labels=[]
    for p in completed:
        m=json.loads(p.read_text())
        left,_=ActionPolicy.load_checkpoint(p.parent/'round_0/policy.pt')
        comparison=root/'models'/f"goal_clean_gaussian_k1_n{m['budget']}_seed{m['seed']}"/'policy.pt'
        if comparison.exists():
            right,_=ActionPolicy.load_checkpoint(comparison)
            warm.append(all(torch.allclose(v,right.state_dict()[k],atol=1e-7,rtol=0) for k,v in left.state_dict().items()))
        else:
            warm.append(False)
        with np.load(p.parent/'matched_clean_labels.npz') as d:
            clean_count=len(d['acts'])
        curve=json.loads((p.parent/'curve.json').read_text())
        good=clean_count==m['additional_queries'] and m['final_labels']==m['initial_labels']+clean_count
        for point in curve:
            if point['round']==0:
                continue
            with np.load(p.parent/f"round_{point['round']}"/'labelled_states.npz') as d:
                good &= len(d['acts'])==point['labels'] and np.all(d['obs'][:,-1]==0)
        matched_labels.append(bool(good))
    refs=list((root/'references').glob('*/metadata.json'))
    density_count=len(list((root/'models').glob('*/action_density.json')))
    fresh_count=len(list((root/'models').glob('*/fresh_noise/evaluation.csv')))
    frozen=json.loads((root/'manifest.json').read_text())
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in frozen['sources'].items()}
    result=dict(supervised_models=len(models),expected_supervised_models=132,
                dagger_pairs=len(completed),expected_dagger_pairs=9,
                frozen_references=len(refs),expected_frozen_references=46,
                action_density_diagnostics=density_count,expected_action_density_diagnostics=60,
                fresh_noise_ablations=fresh_count,expected_fresh_noise_ablations=10,
                same_training_data_across_policy_families=same,
                supervised_artifacts=artifacts,
                dagger_warm_start_matches_controlled_bc=warm,
                exact_dagger_clean_label_counts=matched_labels,
                dagger_label_matching=[dict(budget=c['budget'],seed=c['seed'],labels=c['final_labels'],extra_queries=c['additional_queries']) for c in controls],
                frozen_source_integrity=hashes,
                synthetic_flow_check=json.loads((root/'synthetic_sanity/check.json').read_text()),
                data_checks_passed=json.loads((root/'data/checks.json').read_text())['passed'],
                mechanism_checks=json.loads((root/'mechanism_checks.json').read_text()),
                all_main_conditions_evaluated=all(len(rows[(rows.kind==k)&(rows.condition==c)])>0 for k in ['gaussian','flow','dagger','gail'] for c in ['centered','off_center','stress']))
    result['passed']=len(models)==132 and len(completed)==9 and len(refs)==46 and density_count==60 and fresh_count==10 and same and all(warm) and all(matched_labels) and all(v['passed'] for v in artifacts) and all(hashes.values()) and result['all_main_conditions_evaluated'] and result['synthetic_flow_check']['passed'] and result['data_checks_passed'] and result['mechanism_checks']['passed']
    (root/'audit.json').write_text(json.dumps(result,indent=2))
    return result


def write_report(root, rows, checks):
    teacher_steps=teacher_training_steps('runs/ppo_expert/expert.zip')
    teacher_reference=f'references/ppo_n8_seed0_step{teacher_steps}/evaluation.csv'
    free=rows[(rows.task=='free')&(rows.sampling=='persistent')]
    main=main_comparison(rows)
    goal=rows[(rows.task=='goal')&rows.kind.isin(['gaussian','flow'])]
    cost=rows[rows.kind.isin(['dagger','matched_bc'])&(rows['round']==5)&(rows.condition=='off_center')]
    high=free[(free.budget==8)&(free.chunk==10)]
    density=markdown_table(high,['kind'],'between_modes_fraction')
    final=markdown_table(main,['budget','kind','condition'])
    def rate(df):
        if df.empty: return '暂无'
        return f'{100*df.success.mean():.1f}%'
    free_finding='；'.join(f'{LABELS[k]} {rate(high[high.kind==k])}' for k in ['gaussian','gmm','flow'])
    clean_flow=goal[(goal.kind=='flow')&(goal.chunk==10)&(goal.budget==8)&(goal.condition=='stress')]
    gail_finding='；'.join(f'{n} 条示范 {rate(main[(main.kind=="gail")&(main.budget==n)&(main.condition=="off_center")])}' for n in [2,4,8])
    bc_standard=main[(main.kind=='gaussian')&(main.condition=='off_center')]
    dd_standard=main[(main.kind=='dagger')&(main.condition=='off_center')]
    flow_noise=rows[(rows.task=='free')&(rows.kind=='flow')&(rows.budget==8)&(rows.chunk==10)]
    supervised_meta=[json.loads(p.read_text()) for p in (root/'models').glob('*/metadata.json')]
    training_seconds=sum(m['training_seconds'] for m in supervised_meta)
    label_rows=sorted(set((m['task'],m['regime'],m['budget'],m['valid_expert_labels']) for m in supervised_meta))
    label_table='| 任务 | 数据组 | 轨迹数 | 有效专家标签 |\n|---|---|---:|---:|\n'
    label_table+=''.join(f'| {task} | {regime} | {budget} | {labels} |\n' for task,regime,budget,labels in label_rows)
    text=f'''# Y 形路口模仿学习实验报告

## 完成状态

完整性审计：**{'通过' if checks['passed'] else '尚未全部通过，见 audit.json'}**。监督策略 {checks['supervised_models']}/132；DAgger 与标注匹配 BC 对照 {checks['dagger_pairs']}/9 对；冻结 PPO/GAIL 检查点评估 {checks['frozen_references']}/46。

本报告纳入 {int(rows.episodes.sum())} 个闭环评估回合，含同一确定性模型在相同初态下的重复回合；它们不是同等数量的独立统计样本。

所有表格先计算每个训练种子的指标，再跨种子取均值和样本标准差。主实验 3 个种子；无目标、8 条示范、10 步动作块为 5 个种子。标准差不是置信区间，12 次 latent 采样不作为 12 个独立训练种子。测试地图只有 5 张，不能代表任意道路的泛化能力。

## 主要观察

- 无目标、8 条示范、10 步动作块的安全驶出率：{free_finding}。模式分布与实际安全必须分别看，不能用动作直方图替代闭环结论。
- 有目标任务中，单步 BC 的偏心起步平均成功率为 {rate(bc_standard)}，DAgger 为 {rate(dd_standard)}（各示范预算等权）。如果已经达到上限，这组结果就不能证明 DAgger 优势。
- 8 条示范、10 步 Flow 的分叉压力测试：正常数据 {rate(clean_flow[clean_flow.regime=='clean'])}，恢复混合数据 {rate(clean_flow[clean_flow.regime=='mixed'])}。它检验恢复数据覆盖，不是 Flow 对其他方法必然领先的证据。
- 无目标 Flow 的相同 8 条示范/10 步模型，固定噪声驶出率 {rate(flow_noise[flow_noise.sampling=='persistent'])}，每次重规划重新采样为 {rate(flow_noise[flow_noise.sampling=='fresh'])}；这是推理协议敏感性的消融，不能仅据此确定具体失败机制。
- GAIL 最后固定检查点的偏心起步成功率：{gail_finding}，须同时查看跨种子波动和交互成本。

上述均为实际结果，不按预期排名筛选模型；后文给出各种子、预算、任务条件与失败位置。

## 实验问题与方法背景

行为克隆的分布偏移与误差累积分析参考 Ross 与 Bagnell（2010），在线数据聚合参考 Ross 等（2011）。恢复数据覆盖与条件驾驶分别参考 Laskey 等（2017）和 Codevilla 等（2018）；条件流匹配采用 Lipman 等（2022）的向量场训练目标。原始论文链接列于文末。

问题 A：相同可观测状态允许左右两条安全出口时，单高斯条件均值、GMM 与 Flow 能否表示不同动作模式？这种能力能否转化为闭环安全？

问题 B：目标已指定时，BC 与 Flow 的错误是否来自缺乏恢复状态？补充恢复示范是否比更换动作分布更有效？

问题 C：DAgger 的收益是否来自在学习者访问的状态标注，而不仅仅是获得更多标签？GAIL 是否随着环境交互改善，并存在种子敏感性？

## 协议与公平性

模拟使用 MetaDrive 原生车辆动力学与自定义 Y 分叉块，方向盘为唯一学习动作，共享速度控制器目标 8 m/s，无其他车辆。因此这里的失败主要是偏离车道/道路，不能解释为与交通车辆碰撞的统计。

控制周期 0.1 s、最长 400 步；有目标任务沿指定路线判断横向误差，|误差|>1.6 m 或原生出道路/碰撞信号记失败，到达由 MetaDrive 原生目的地信号判断。无目标任务到两条有效道路中心线集合的距离>1.6 m 或原生出道路/碰撞记失败，驶入任一出口直线末端 5 m 范围且在车道宽度内记成功。两种任务成功标准不同，只在各自任务内部比较。

车道保持失败可能早于车辆离开物理路面；本报告的失败率不等于碰撞率，也不等于原生实际出道路率。

冻结 PPO 专家不继续更新；它是自动专家，结果不是“真人示范”实验。原任务的 2/4/8 条初始示范分别含 247/495/998 个有效标签。末尾吸收填充从全部 BC、Flow 与新 DAgger 监督标签中剔除；GAIL 延用先前固定 400 步吸收状态训练协议。环境交互步数含填充，不等同于有效物理控制步数。

{label_table}

有目标任务观测为 12 维，含目标支路与目标路线预览。无目标任务另外使用 24 维观测，移除目标支路、目标相对误差、所选路线预览，同时保留两条支路几何。左右示范成对采集，初始观测逐元素一致。无目标成功定义为安全完成任一出口；机制检查分别重放左右专家轨迹，确认不受隐藏导航目标影响。

训练、验证、测试地图分离；验证为 700/701，正式测试为 1100–1104。无目标训练地图 0–3，有目标初始示范 0–7。测试专家轨迹仅供参考原型与机制审计，不进入训练或归一化。模型用冻结预算训练到末尾，无测试检查点选择。

三类监督策略均为两层 128 宽 MLP；Flow 还输入噪声动作及时间嵌入，GMM 输出两个分量，因此参数量并非完全一致，详见 `seed_metrics.csv`。Gaussian 和 GMM 使用 `imitation.BC`；Flow 使用 PyTorch 条件流匹配损失 v≈a−z，x_t=(1−t)z+ta；推理 16 次 Euler 积分。动作归一化尺度 0.2。Gaussian 执行条件均值；GMM 和 Flow 执行生成的单个动作块，不对左右方案求平均。

监督模型的参数数只含动作策略，PPO/GAIL 保存的 policy 还含价值网络，因此 CSV 中这些总参数数不能直接当成相同口径的 actor 容量比较。训练在所选 CUDA 设备上执行，推理评估使用 CPU，软件版本记录在 `manifest.json`。

动作块长度分别为 1 与 10，长度 10 每次执行前 2 步后重规划，三类策略协议一致。默认每回合固定噪声（GMM 同时固定分量分位数），另比较每次重规划重新采样。固定噪声可减少方案切换，但不是严格的离散意图保证。

Gaussian 是确定性条件均值，相同地图上的 12 次 latent 试验轨迹会重复；这些重复不增加它的独立样本量，也不参与训练种子数统计。所有推理延迟在 CPU 测量；共享机器并发导致计时抖动，表中延迟不作为隔离硬件基准。132 个监督模型的累计梯度训练墙钟时间为 {training_seconds/60:.1f} 分钟（并发任务用时相加，不等于总历时，未计评估、DAgger 与既有 GAIL 成本）。

无目标任务每类策略 8000 次梯度更新，初始决策窗口共同赋予 32 倍权重，以免罕见的相同状态分叉选择被后续大量单模态行驶窗口淹没。这只改变样本权重，不增加专家标签；实际不同窗口数与标签数另记。有目标为 1200 次更新。超参数只用验证地图确定；早期 2000 次更新/无加权 pilot 和最终验证 pilot 均保留在 `pilot/`、`pilot_v2/`，不纳入正式表格。

独立的合成分布检查固定观测，目标为等概率的 10 步动作块 ±0.1，同一 Flow 实现重建了左右两峰（检查结果 `synthetic_sanity/check.json`）。它用于排查实现/采样器问题，不作为驾驶成绩、不参与任务调参；通过该检查不能保证复杂驾驶条件下已充分拟合。几何机制检查中的恒定零转向探针在分叉曲线段失败，也不能因此认定闭环 Gaussian BC 会始终输出零。

## A. 多模态表示与实际驶出

![无目标成功率](figures/free_success.png)

{markdown_table(high,['kind'])}

其中分叉曲线段的首次失败占比（分母为全部回合）：

{markdown_table(high,['kind'],'failure_fork_curve')}

![动作分布](figures/action_modes.png)

动作块投影将专家两个原型映射为 −1/+1，两者平均为 0。|投影|<0.25 是两模式之间的动作比例，属于表示诊断，不是车辆失败率。仅在预先固定测试地图 1100 的相同初始状态取 512 次样本。

{density}

![完整轨迹](figures/free_trajectories.png)

图中展示预先固定的 seed 0、地图 1100 的全部 12 次 latent 试验，虚线为两条专家路线，红叉为失败位置，不按成功/失败挑选回合。高模式覆盖必须同时有足够安全率；只统计成功样本中的左右比例会隐藏大量失败。

{markdown_table(high,['kind'],'left_success_fraction')}

{markdown_table(high,['kind'],'right_success_fraction')}

以下是“同一测试地图的 12 次采样中，左右各至少有一次安全驶出”的地图占比，分母包括没有成功回合的地图。它比把不同地图或不同训练种子的左/右结果混合，更接近相同状态下的安全多样性；确定性 Gaussian 的该指标应为 0。

{markdown_table(high,['kind'],'maps_with_both_safe_exits_fraction')}

噪声时序消融（同一组模型，无追加训练）：

{markdown_table(rows[(rows.task=='free')&(rows.budget==8)&(rows.chunk==10)&rows.kind.isin(['gmm','flow'])],['kind','sampling'])}

## B. 有目标任务与恢复数据

该任务的支路目标已经进入观测，因此左右示范的边缘动作分布即便有两峰，也不等于同一条件状态具有冲突标签；不能把这里所有 BC 失败归因于左右动作平均。A 使用独立观测和成功标准，专门检验真正的条件多模态。

中心起步：距分叉 18 m、零偏移；偏心起步：±0.8 m、朝中心 0.08 rad；分叉压力测试：距分叉 1 m、±0.8 m、朝中心 0.3 rad，明显超出普通示范起点。压力测试结果不能混入普通成功率。

普通专家示范起点含 ±0.10 m 横向、±0.015 rad 航向的小随机扰动，不是绝对零误差；恢复示范从 ±0.8 m 起步。无目标预算 2/4/8 对应 1/2/4 张地图的左右成对示范，有目标预算对应 2/4/8 张地图，因此增加预算也增加地图多样性，不能把全部收益仅解释为同一场景更多重复标签。

恢复数据组与正常组均为 2/4/8 条轨迹、保持对应地图及目标，将后一半正常轨迹替换为专家恢复轨迹。轨迹条数匹配，有效标签数可能略有不同，记录在 `seed_metrics.csv`；此对照不是严格逐标签预算匹配。后面的 DAgger 对照才严格匹配额外查询数。

![恢复对照](figures/goal_recovery.png)

8 条示范、单步动作策略：

{markdown_table(goal[(goal.budget==8)&(goal.chunk==1)],['regime','kind','condition'])}

恢复成功定义：150 步内连续 20 步满足 |横向误差|<0.25 m、|航向误差|<0.05 rad 且速度>2.5 m/s。它是局部稳定恢复指标，必须结合最终路线成功率看。OOD 指标是相对该组训练示范前三维状态的最近邻距离代理（横向/航向/速度缩放），不是完整状态分布距离，也不能跨不同参考数据组直接解释为因果差异。

![状态偏移与恢复](figures/state_shift_recovery.png)

此图只选普通 clean 数据组；相同预算下各算法的 OOD 参考均为相同的初始正常示范，DAgger/GAIL 同样不随在线数据增加而更换参考。横向误差按 0.25 m、航向按 0.1 rad、速度按 2 m/s 缩放，最近邻欧氏距离大于 1 记为训练局部支持之外。它衡量访问状态偏移；与失败的相关性仍不能单独证明误差累积的因果方向。

偏心/压力测试引入的外部初始分布变化，与策略闭环误差诱发的后续状态偏移都会进入该指标；应结合中心起步对照和同场景专家轨迹区分，不能将所有 OOD 都称为 BC 自身的误差累积。

![误差随时间变化](figures/error_evolution.png)

误差时间图固定 n=2、seed 0、地图 1100、目标 0、+0.8 m 起步，所有方法共用场景，未按失败结果挑选回合；末尾叉号标记首次失败。它帮助区分回中、持续偏离与分叉后的误差变化，完整总体结果仍以上面的跨种子统计为准。

## C. DAgger 与 GAIL

DAgger 以与受控 Gaussian BC 相同的权重、优化器和归一化热启动；5 轮、每轮 800 个固定时域环境步，每轮 300 次 BC 更新，β 从 1 线性降至 0。新标签只统计吸收前真实专家调用。标签匹配 BC 在同一批访问地图/目标上由专家控制采集，使用与每轮 DAgger 完全相同的累计有效标签数、训练更新数与初始归一化。它隔离了“更多标签/训练”因素，但两种策略访问状态和新数据顺序必然不同。

共同专家自身的 PPO 训练为 {teacher_steps} 个环境步，取自通过质量门槛的专家验证记录，未计入模仿学习阶段的示范/交互预算；这项共同前置成本应在端到端资源比较时补回。BC/Flow 不与训练环境交互；每个新 DAgger 为 4000 个固定时域交互步并额外查询专家；每个既有 GAIL 最终为 294912 个训练交互步、不追加专家查询。匹配 BC 采集新纯专家数据也需要专家执行环境步，其精确专家查询预算与 DAgger 相同，不能称为完全零交互的控制组。

![标注成本曲线](figures/dagger_label_cost.png)

{markdown_table(cost,['budget','kind'])}

![状态覆盖](figures/label_state_coverage.png)

每一对 DAgger/BC 的精确初始/新增标签数见 `audit.json`；阶段数据见 `seed_metrics.csv`。PPO 在不同访问状态的标签质量也可能不同，这不是人类反馈实验。

![GAIL 学习曲线](figures/gail_learning.png)

![判别器诊断](figures/gail_discriminator.png)

补充图固定 seed 0，展示训练批次上的判别器准确率（8 轮平滑）与真实驾驶成功率。前者只是专家/生成器样本可分性的训练诊断，接近 100% 不表示驾驶学好了；本图没有独立判别器验证集，不能仅凭它宣称判别器过拟合。阶段步数由日志 global_step×1024 对齐，数据另存 `gail_discriminator_diagnostic.csv`。

GAIL 使用已经训练过的 32768、98304、163840、229376、294912 步模型，在新测试地图统一重评估；不因新测试表现再选择模型或继续调参。本次没有重复训练这些相同 GAIL 检查点。最后固定比较 294912 步结果。GAIL 使用先前 64×64 actor、不同训练损失及吸收状态占用协议；与新 128×128 BC/Flow 的主表是系统基线比较，不能当成只改变损失函数的严格消融。Flow 与 Gaussian 的受控对照更适合分析表示能力。

本次受控 BC 也与原视频中的旧 BC 不同：旧模型为 64×64、20 个 epoch，本次为 128×128、训练数据归一化、1200 次梯度更新。训练预算和模型改变可能使原先的失败消失，不能将新旧成功率差异单独归因于某个因素。原模型和原视频保持原样。

## 主任务结果与失败位置

![主比较](figures/main_comparison.png)

{final}

![失败位置](figures/failure_location.png)

失败位置通过车辆与有限道路中心线的投影标注为接近段、分叉曲线段、出口直线段；`fork_curve` 指整个弯曲分流段，不只是几何分叉的一个点。每回合记录首次失败；图中分母为全部回合，另在 `seed_metrics.csv` 给出“已经到达分叉后在分叉段失败”的条件概率，避免把分叉前失败混为分叉问题。

## 可支持的结论与限制

单高斯的平均动作、多模态生成质量、缺少恢复数据、在线分布偏移是不同问题，应分别由 A/B/C 的对照证据判断。不能预设“BC 在 Y 口必失败”“Flow 必然解决冲出路口”或“DAgger 必然优于同预算 BC”。尤其是单高斯闭环可能通过细小状态变化选中一条支路，而生成模型即使初始动作分布有两峰，也可能在重规划或离开示范状态后失败。正常任务出现成功率上限时，应如实报告，不制造难例来保证算法排名。

不同动作分布使用相同梯度更新预算，但损失收敛速度并不相同；本次没有在测试集上为 Flow 追加调优。若某组 Flow 表现较差，只能说明当前小样本基线与推理协议的局限，不能证明流匹配方法本身无法解决该任务。当前实验也未完全分离采样误差、时序一致性、模型拟合误差对失败的各自贡献。

有效独立训练种子仅 3（关键 A 组为 5），地图数量少、无交通车辆、车速由共享控制器固定，结果限于这一实验设定。恢复压力测试不保证物理可恢复，PPO 上限见 `{teacher_reference}`。本实验尚不支持真人数据、小样本普适性或真实道路部署结论。

有目标观测提供横向/航向误差及目标路线预览，共享速度控制器又简化了纵向控制；这会使小数据 BC 在充分更新后也表现很好。普通场景缺少明显差距时，正确结论是当前任务未显示该优势，不能否定已有模仿学习研究中的分布偏移风险，也不能将成功外推到更复杂交通环境。

## 复现与文件

使用项目的 `aiaa5034-rl` Conda 环境；配置为 `config.yaml`，冻结来源与专家 SHA256 见 `manifest.json`，机制测试见 `mechanism_checks.json`，最终完整性检查见 `audit.json`。每个模型保存 `policy.pt`、元数据、逐回合 `evaluation.csv`、逐步 `traces.csv`，所有图同时导出 PNG/PDF。

在项目根目录运行：

```bash
conda activate aiaa5034-rl
python -m flow_study.run --gpus 0
python -m flow_study.references
python -m flow_study.report
```

运行器默认使用 GPU 0，多卡运行可用 `--gpus 0,1` 指定。所有配置的普通训练种子与额外多模态种子都会分配到所选 GPU。完整模型评估缓存后可断点续跑；未完成 DAgger 目录会保留为 incomplete 归档后重新运行，避免重复加载标签。

## 方法来源

- Ross & Bagnell, 2010：[Efficient Reductions for Imitation Learning](https://proceedings.mlr.press/v9/ross10a.html)。
- Ross et al., 2011：[DAgger](https://proceedings.mlr.press/v15/ross11a.html)。
- Laskey et al., 2017：[DART: Noise Injection for Robust Imitation Learning](https://proceedings.mlr.press/v78/laskey17a.html)。
- Codevilla et al., 2018：[End-to-End Driving via Conditional Imitation Learning](https://doi.org/10.1109/ICRA.2018.8460487)。
- Ho & Ermon, 2016：[Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476)。
- Lipman et al., 2022：[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)。
- 动作块/重规划相关参考：[Diffusion Policy](https://arxiv.org/abs/2303.04137)；本项目的生成策略使用 Flow Matching，不是复现该论文完整视觉扩散策略。
'''
    (root/'report.md').write_text(text)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='runs/flow_study');p.add_argument('--partial',action='store_true');p.add_argument('--preview',action='store_true');a=p.parse_args()
    root=Path(a.root);rows=collect(root);rows.to_csv(root/'seed_metrics.csv',index=False)
    metrics=['success','recovery_success','lateral_mae','state_ood_fraction','failure_fork_curve','fork_failure_given_reached_fork','inference_median_ms','inference_p95_ms']
    summary=aggregate(rows,['task','kind','regime','chunk','budget','condition','sampling','round','environment_steps'],metrics)
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(root/'summary.csv',index=False)
    if a.partial:
        print(f'PARTIAL rows={len(rows)} models={len(list((root/"models").glob("*/metadata.json")))}');return
    checks=audit(root,rows);plots(root,rows);write_report(root,rows,checks)
    print(json.dumps(dict(passed=checks['passed'],supervised=checks['supervised_models'],dagger_pairs=checks['dagger_pairs'],references=checks['frozen_references'])))
    if not a.preview:
        assert checks['passed'], 'Incomplete experiment matrix or failed integrity audit'


if __name__=='__main__':main()
