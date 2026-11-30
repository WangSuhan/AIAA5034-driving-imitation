# Imitation Learning for Driving

MetaDrive experiments comparing **BC, DAgger, and GAIL** under limited PPO demonstrations, with a separate **Gaussian / GMM / Flow Matching BC** study of obstacle avoidance.

The project examines two different difficulties:

- **Goal-conditioned Y road:** recovering from off-center states and maintaining the instructed route.
- **Central obstacle:** learning from left/right bypasses with the same observed start and destination.

All learned actions are continuous steering commands. A common speed controller handles longitudinal motion.

![Native MetaDrive view of the goal-conditioned Y-road task](docs/images/metadrive-y-road.png)

*Y-road replay from presentation slide 3. The rendered view illustrates the task; policies receive state observations.*

## Driving examples

Selected MetaDrive rollouts at **2× playback**. The three main previews animate below; click any preview to open its full-resolution MP4. Aggregate measurements are in [Representative results](#representative-results), and case conditions are recorded in the [media manifest](docs/media/manifest.json).

### Recovery on the Y road

[![PPO, BC, DAgger and GAIL recovering from the same off-center start](docs/media/01_y_road_comparison.gif)](docs/media/01_y_road_comparison.mp4)

From the same off-center start, the PPO expert, DAgger and the displayed GAIL policy complete the route, while BC crosses the lane-error limit. The students start with **two demonstrations**; DAgger also receives corrective expert labels. BC, DAgger and GAIL use training seeds 2, 0 and 1, respectively. **[Watch MP4 · 7.15 s](docs/media/01_y_road_comparison.mp4)**

### Two safe bypasses can have an unsafe mean

[![The PPO expert avoids the obstacle while averaged expert controls cause a collision](docs/media/02_expert_action_averaging.gif)](docs/media/02_expert_action_averaging.mp4)

The PPO expert clears the obstacle, while the **open-loop average of two expert control sequences** drives into it. This probe illustrates the effect of averaging left/right plans; the learned Gaussian BC controller is evaluated separately with feedback. **[Watch MP4 · 5.25 s](docs/media/02_expert_action_averaging.mp4)**

### Flow BC with more training

[![Matched Flow BC policies at 8,000 and 100,000 training updates](docs/media/05_flow_training_progress.gif)](docs/media/05_flow_training_progress.mp4)

With **eight demonstrations** and the same scenario, training seed and latent sample, the 8,000-update policy crosses the road boundary, while the 100,000-update policy completes the bypass. **[Watch MP4 · 5.25 s](docs/media/05_flow_training_progress.mp4)**

<details>
<summary>More examples: Gaussian BC outcomes and multimodal bypasses</summary>

| Gaussian BC: success and failure | GMM and Flow: both bypass directions |
| --- | --- |
| [![Gaussian BC success and collision](docs/media/03_gaussian_bc_examples.jpg)](docs/media/03_gaussian_bc_examples.mp4) | [![GMM and Flow samples bypass the obstacle on opposite sides](docs/media/04_gmm_flow_two_modes.jpg)](docs/media/04_gmm_flow_two_modes.mp4) |
| A successful bypass at 8,000 updates (seed 0) and a collision at 100,000 updates (seed 2). | At 100,000 updates, each seed-0 policy produces successful left and right bypasses from the same observed start using different episode latents. |
| [Watch MP4 · 5.25 s](docs/media/03_gaussian_bc_examples.mp4) | [Watch MP4 · 5.25 s](docs/media/04_gmm_flow_two_modes.mp4) |

Both examples use eight demonstrations. Within each GMM/Flow policy, weights stay fixed across the two sampled rollouts, and each latent is held fixed throughout its episode.

</details>

## Representative results

The plots below are extracted from presentation slides 6 and 11. They show means over three training seeds; shaded bands and error bars indicate sample standard deviations. The two tasks are evaluated separately.

### Y-road recovery

![Off-center Y-road success for BC, DAgger and GAIL with 2, 4 and 8 initial expert demonstrations](docs/images/y-road-recovery.png)

With **two initial demonstrations**, BC achieves **100% centered-start success** but only **33.3% off-center success** from starts offset by ±0.8 m. DAgger reaches **100% off-center success**. The plot shows off-center results on five unseen maps across the three demonstration budgets.

The methods have different learning costs: DAgger collects additional corrective expert labels, while GAIL uses 294,912 environment interactions without new expert labels. Matching initial demonstration counts does not match total supervision or interaction budgets.

### Obstacle avoidance and training budget

![Obstacle completion for Gaussian, GMM and Flow policies after 8,000 and 100,000 training updates](docs/images/obstacle-training-budget.png)

With **eight demonstrations**, continuing training changes completion on five held-out obstacle configurations:

| Policy | 8,000 updates | 100,000 updates |
| --- | --- | --- |
| Gaussian | 33.3% | 60.0% |
| GMM | 86.7% | 95.0% |
| Flow Matching | 82.2% | 100.0% |

GMM and Flow use a fixed latent per episode for these results. Within each policy family, the data, network and execution settings stay fixed as training continues. The change illustrates why training budget matters when comparing these policies.

These are the recorded experiments. Their PPO teacher came from a two-stage training history; the current teacher entry point starts directly with the final reward settings. Retraining follows the protocol and produces new measurements. Exact replay of the recorded policies requires the original checkpoints, which are kept outside this code repository.

## Repository layout

| Location | Purpose |
| --- | --- |
| `train_expert.py` | PPO teacher training and validation gate |
| `experiment.py`, `run_matrix.py`, `configs/` | Primary BC/DAgger/GAIL experiments |
| `continue_gail.py`, `summarize_continued.py` | Fixed-budget GAIL continuation and analysis |
| `lane_env.py`, `y_fork.py` | Goal-conditioned MetaDrive environment and Y-road geometry |
| `obstacle_study/` | Obstacle environment, demonstrations, training, evaluation and probes |
| `flow_study/` | Shared Gaussian/GMM/Flow policies and supporting Y-road controls |
| `scripts/` | Setup and complete experiment commands |
| `docs/media/` | Short MetaDrive videos and animated previews |
| `docs/EXPERIMENTS.md` | Protocols, individual commands and artifact requirements |

Training outputs are written to `runs/` and excluded from Git. Selected videos and previews are included under `docs/media/`; trained policies, caches, simulator assets and lecture PDFs remain excluded.

## Setup

Use Linux, Git and Conda with Python 3.10. From the repository root:

```bash
bash scripts/setup_metadrive.sh
conda env create -f environment.yml
conda activate aiaa5034-rl
python -m metadrive.pull_asset
export SDL_VIDEODRIVER=dummy
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
```

MetaDrive is pinned to commit `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`. Keep its checkout under `vendor/metadrive`, which is installed in editable mode by `environment.yml`. Core Python and simulator dependencies are pinned in `requirements.txt`; `requirements-lock.txt` records the original complete installation, including its CUDA dependencies.

Check native physics and both Y-road branches before training:

```bash
python verify_env.py --device cpu
# Also require a usable CUDA device:
python verify_env.py --device cuda
```

## Run the experiments

With the environment activated, the following commands use GPU 0:

```bash
# PPO teacher, 27 primary policies, and GAIL continuation to 294,912 steps
bash scripts/reproduce_y_road.sh 0

# Paired obstacle demonstrations, Gaussian/GMM/Flow, and training-duration study
bash scripts/reproduce_obstacle.sh 0
```

The obstacle command trains all three demonstration budgets at 8,000 updates and continues every eight-demo model to 20,000, 50,000 and 100,000 updates. It evaluates the fixed and resampled-noise protocols specified by the experiment configuration.

For a short primary training check after a teacher is available:

```bash
bash run.sh --config configs/smoke.yaml --out runs/smoke --device cuda
```

See [the experiment guide](docs/EXPERIMENTS.md) for individual training stages, resuming, supporting controls and archived-case tools.

## Checks

```bash
python -m compileall -q .
python -m pytest -q
```

The lightweight checks do not launch long training runs. Full historical report audits additionally require the original artifact directory described in the experiment guide.

