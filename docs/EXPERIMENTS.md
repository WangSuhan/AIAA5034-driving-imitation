# Experiment guide

Run commands from the repository root after activating `aiaa5034-rl`. Keep the default `runs/` paths when using the report builders.

## 1. PPO teacher

```bash
python train_expert.py --device cuda --out runs/ppo_expert
```

Teacher training uses maps 200–499 and validates on maps 500–504. The export gate requires at least 95% route success and 90% off-center recovery. A successful run writes `expert.zip` and `validation.json`; the primary experiment checks that the gate passed.

To continue a run that has not passed the gate:

```bash
python train_expert.py --device cuda --out runs/ppo_expert --resume --max-steps 2000000
```

The recorded 151,552-step expert was trained in two stages, first with weaker tracking penalties and then with the final penalties. The current entry point uses the final rewards from the start. Archive weights are required for exact replay of the report.

## 2. Primary Y-road comparison

```bash
python run_matrix.py --config configs/baseline.yaml --out runs/baseline --gpus 0
python audit_policies.py --run runs/baseline --device cuda
python continue_gail.py --source runs/baseline --out runs/gail_continued \
    --gpus 0 --target-steps 294912
python summarize_continued.py --source runs/baseline --run runs/gail_continued
```

`run_matrix.py` accepts one or more GPU IDs, such as `--gpus 0 1 2`, and distributes all three training seeds across them. Add `--resume` to reuse completed primary runs.

| Setting | Primary protocol |
| --- | --- |
| Initial demonstrations | 2 / 4 / 8 |
| Training seeds | 0 / 1 / 2 |
| Student actor | Two 64-unit hidden layers |
| BC | 20 supervised epochs |
| DAgger | Five 800-step rounds, with additional expert labels |
| GAIL | 32,768-step initial run, continued to fixed 294,912 steps |
| Evaluation | Five unseen maps, two branch instructions, three start offsets |

The comparison matches initial demonstration count. DAgger subsequently collects corrective labels, which are counted separately. The observation contains route previews and the instructed branch.

## 3. Central-obstacle comparison

```bash
python -m obstacle_study.data
python -m obstacle_study.train --seed 0 --device cuda
python -m obstacle_study.train --seed 1 --device cuda
python -m obstacle_study.train --seed 2 --device cuda
python -m obstacle_study.train --summarize-only
python -m obstacle_study.probes
```

The frozen PPO expert tracks privileged left/right references. Student observations omit the bypass side, and paired demonstrations have the same initial observation and destination. Training, validation and test configurations are disjoint.

`obstacle_study/config.json` fixes the three demonstration budgets, action chunk length 10, two executed controls per replan, 128-unit networks, optimizer, 16 Flow integration steps and evaluation trials. All eight-demo models continue to the full 100,000-update budget by default.

To train only the initial budget or resume evaluation:

```bash
python -m obstacle_study.train --seed 0 --device cuda --max-updates 8000
python -m obstacle_study.train --seed 0 --device cpu --eval-only
```

The first command intentionally truncates the duration study. Rerunning the normal training command resumes from saved optimizer and random-generator state.

## 4. Supporting Y-road controls

The `flow_study` package contains the stronger BC and annotation-matched DAgger control, as well as the earlier goal-free Y-road representation study. The obstacle models import its shared `ActionPolicy` implementation.

```bash
python -m flow_study.data
python -m flow_study.verify
python -m flow_study.run --gpus 0
python -m flow_study.references
python -m flow_study.report
```

This is a larger supplementary matrix. `flow_study.run` supports one or more comma-separated GPU IDs and includes the additional multimodal seeds specified in `flow_study/config.yaml`. The reference evaluation also requires the primary and continued GAIL checkpoints.

## 5. Report assets and archive tools

The tracked `report.tex`, figures and tables are sufficient to compile the recorded report. Exported CSV/JSON/NPZ evidence is kept under `reports/bc_dagger_gail/data/`.

Regenerating scientific figures from new runs requires their source measurements and, for selected snapshots and mode samples, the corresponding checkpoints:

```bash
python reports/bc_dagger_gail/collect_cases.py
python reports/bc_dagger_gail/build_figures.py
python reports/bc_dagger_gail/obstacle_figures.py
python reports/bc_dagger_gail/compact_tables.py
python reports/bc_dagger_gail/compact_native_figures.py
python reports/bc_dagger_gail/essential_mode_figure.py
```

`collect_cases.py` and `video_cases.py` select recorded checkpoints and assert their expected outcomes. They are archive replay tools. For a new teacher or new training run, select and label the new cases before using these scripts.

`validate_and_package.py` verifies the original checkpoint hashes, legacy probes, immutable contact audits and complete evaluation matrix. It is an archive-integrity check, separate from the lightweight code tests. To run it, restore the original `runs/` and relevant frozen sources next to this repository.

`obstacle_study/relabel_contacts.py` is a migration audit for the historical collision-label correction. The current environment already uses the corrected terminal categories, so new runs use the standard training and evaluation commands.

## Output handling

Models, demonstrations generated by new runs, detailed trajectories, logs and videos stay under ignored output directories. Third-party MetaDrive code and downloaded assets remain in `vendor/`. No training weights or simulator assets are needed to read or compile the report.
