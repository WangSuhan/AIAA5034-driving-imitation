"""Reproduce selected measured obstacle cases and capture native simulator frames."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from obstacle_study.environment import ObstacleEnv
from obstacle_study.models import ActionPolicy, ChunkController

ROOT = Path('runs/obstacle_study')
REPORT = Path('reports/bc_dagger_gail')


def native_frame(env):
    return env.sim.render(mode='topdown', screen_size=(900, 450), film_size=(4000, 4000),
        scaling=16., window=False, camera_position=[env.obstacle_x, 0.], center_on_map=False)


def learned_definition(kind, update, preferred_success, label):
    rows = []
    for seed in range(3):
        folder = ROOT/'models'/f'{kind}_k10_n8_seed{seed}'/'test'/f'update_{update:06d}_fixed'
        if not (folder/'episodes.csv').exists():
            continue
        frame = pd.read_csv(folder/'episodes.csv')
        frame['folder'] = str(folder)
        rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    preferred = frame[frame.success == int(preferred_success)]
    chosen = (preferred if len(preferred) else frame).sort_values(['scenario_id','seed','repeat']).iloc[0]
    return dict(label=label, kind=kind, update=update, seed=int(chosen.seed),
        scenario_id=int(chosen.scenario_id), repeat=int(chosen['repeat']),
        expected_success=bool(chosen.success), folder=chosen.folder)


def main():
    torch.set_num_threads(2)
    target = REPORT/'data/obstacle_study/native_cases'
    target.mkdir(parents=True, exist_ok=True)
    figures = REPORT/'figures'
    definitions = [dict(label='PPO expert: left bypass', kind='expert', scenario_id=1100,
                        expected_success=True),
                   dict(label='Mean expert tape', kind='mean', scenario_id=1100,
                        expected_success=False),
                   learned_definition('gaussian', 100000, True, 'Gaussian BC: 100k updates'),
                   learned_definition('gmm', 100000, True, 'GMM BC: 100k updates'),
                   learned_definition('flow', 8000, False, 'Flow BC: 8k updates'),
                   learned_definition('flow', 100000, True, 'Flow BC: 100k updates')]
    # Show an actual matched before/after Flow trial under the same initial noise.
    before = definitions[4]
    after_folder = ROOT/'models'/f"flow_k10_n8_seed{before['seed']}"/'test'/'update_100000_fixed'
    after_rows = pd.read_csv(after_folder/'episodes.csv')
    after_row = after_rows[(after_rows.scenario_id==before['scenario_id']) &
                           (after_rows['repeat']==before['repeat'])].iloc[0]
    definitions[5] = dict(label='Flow BC: 100k updates',kind='flow',update=100000,
        seed=before['seed'],scenario_id=before['scenario_id'],repeat=before['repeat'],
        expected_success=bool(after_row.success),folder=str(after_folder))
    config = json.loads((ROOT/'config.json').read_text())
    env = ObstacleEnv(horizon=config['horizon'])
    manifest = []
    try:
        for index, definition in enumerate(definitions):
            sid = definition['scenario_id']
            if definition['kind'] == 'expert':
                source = ROOT/'data/test'/f'scenario{sid:04d}_side+1.npz'
                with np.load(source) as episode:
                    actions = episode['acts'].copy()
                capture_step = None
            elif definition['kind'] == 'mean':
                source = ROOT/'probes/trajectories.csv'
                trace = pd.read_csv(source)
                trace = trace[(trace.scenario_id==sid)&(trace.intervention=='arithmetic_mean')&(trace.step>0)]
                actions = trace.steer.to_numpy(dtype=np.float32)[:,None]
                capture_step = len(actions)
            else:
                source = Path(definition['folder'])/'trajectories.csv'
                trace = pd.read_csv(source)
                episodes = pd.read_csv(Path(definition['folder'])/'episodes.csv')
                row_index = episodes.index[(episodes.scenario_id==sid)&(episodes['repeat']==definition['repeat'])][0]
                trace = trace[trace.episode==row_index]
                actions = trace.steer.to_numpy(dtype=np.float32)[:,None]
                capture_step = None if definition['expected_success'] else len(actions)
            obs, info = env.reset(seed=sid, options={'scenario_id':sid,'side':1,'offset':0.,'heading':0.})
            geometry = env.geometry()
            if capture_step is None:
                if definition['kind']=='expert':
                    with np.load(source) as episode:
                        # Stored expert poses precede each action.
                        capture_step = int(np.argmin(abs(episode['xy_yaw'][:,0]-env.obstacle_x)))+1
                else:
                    capture_step = int(trace.iloc[np.argmin(abs(trace.x-env.obstacle_x))].step)
            if definition['kind'] not in ['expert','mean']:
                checkpoint = ROOT/'models'/f"{definition['kind']}_k10_n8_seed{definition['seed']}"/'checkpoints'/f"update_{definition['update']:06d}.pt"
                policy, _ = ActionPolicy.load_checkpoint(checkpoint, device='cpu')
                latent_seed = definition['seed']*1000003 + sid*101 + definition['repeat']*13
                controller = ChunkController(policy, latent_seed, execute=config['execute'], fresh=False)
                definition['checkpoint'] = str(checkpoint)
                definition['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            image_path = figures/f'obstacle_case_{index+1:02d}_native.png'
            max_action_difference = 0.
            max_position_difference = 0.
            for step, action in enumerate(actions, start=1):
                if definition['kind'] not in ['expert','mean']:
                    predicted = controller.action(obs)
                    max_action_difference = max(max_action_difference, float(np.max(abs(predicted-action))))
                    np.testing.assert_allclose(predicted,action,atol=2e-5,rtol=0)
                obs, _, terminated, truncated, info = env.step(action)
                if definition['kind'] not in ['expert','mean']:
                    reference = trace.iloc[step-1]
                    position_difference = float(np.linalg.norm([info['x']-reference.x,info['y']-reference.y]))
                    max_position_difference = max(max_position_difference, position_difference)
                    assert position_difference < 1e-3, position_difference
                if step == capture_step:
                    Image.fromarray(np.asarray(native_frame(env),dtype=np.uint8)).save(image_path)
                    definition['snapshot_info'] = info.copy()
                if terminated or truncated:
                    break
            assert bool(info['success']) == definition['expected_success'], definition
            assert image_path.exists()
            definition.update(snapshot=str(image_path), capture_step=capture_step, result=info,
                source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                geometry=geometry, selection='First matching outcome by scenario, training seed and latent trial; fallback first observed outcome.')
            definition['max_replayed_action_difference'] = max_action_difference
            definition['max_replayed_position_difference_m'] = max_position_difference
            manifest.append(definition)
            print(definition['label'],info['success'],info['collision'],flush=True)
    finally:
        env.close()
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2))
    plot_cases(manifest)


def plot_cases(manifest):
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42})
    fig, axes = plt.subplots(2,3,figsize=(12,8.2))
    for ax, definition in zip(axes.flat,manifest):
        ax.imshow(Image.open(definition['snapshot']))
        # Common viewport in the original native frame; raw snapshots are retained intact.
        ax.set_xlim(260,640)
        ax.set_ylim(375,75)
        outcome = 'Success' if definition['expected_success'] else 'Collision' if definition['result']['collision'] else 'Failure'
        detail = f"scenario {definition['scenario_id']}"
        if 'seed' in definition:
            detail += f", seed {definition['seed']}"
        if definition['kind'] in ['gmm','flow']:
            detail += f", trial {definition['repeat']}"
        ax.set_title(f"{definition['label']}\n{outcome}\n{detail}",fontsize=11,pad=9)
        ax.axis('off')
    fig.tight_layout()
    for extension in ['pdf','png']:
        fig.savefig(REPORT/'figures'/f'obstacle_native_cases.{extension}',dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    import sys
    if '--plot-only' in sys.argv:
        plot_cases(json.loads((REPORT/'data/obstacle_study/native_cases/manifest.json').read_text()))
    else:
        main()
