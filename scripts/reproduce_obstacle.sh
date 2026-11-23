#!/usr/bin/env bash
# Run all three policy families, budgets, seeds, and extended checkpoints.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
experiment_gpu="${1:-0}"
export CUDA_VISIBLE_DEVICES="$experiment_gpu"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.runtime/matplotlib}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

if [[ ! -f runs/ppo_expert/expert.zip ]]; then
    printf '%s\n' "Train or restore runs/ppo_expert/expert.zip before collecting obstacle demonstrations." >&2
    exit 1
fi
if [[ ! -f runs/obstacle_study/data/checks.json ]]; then
    python -m obstacle_study.data
fi
for experiment_seed in 0 1 2; do
    python -m obstacle_study.train --seed "$experiment_seed" --device cuda
done
python -m obstacle_study.train --summarize-only
python -m obstacle_study.probes
