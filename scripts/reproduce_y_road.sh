#!/usr/bin/env bash
# Train a teacher, the primary matrix, and the fixed-budget GAIL continuation.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
experiment_gpu="${1:-0}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.runtime/matplotlib}"
export HF_HOME="${HF_HOME:-$PWD/.runtime/huggingface}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

if [[ ! -f runs/ppo_expert/expert.zip ]]; then
    CUDA_VISIBLE_DEVICES="$experiment_gpu" python train_expert.py --device cuda --out runs/ppo_expert
fi
python run_matrix.py --config configs/baseline.yaml --out runs/baseline --gpus "$experiment_gpu" --resume
CUDA_VISIBLE_DEVICES="$experiment_gpu" python audit_policies.py --run runs/baseline --device cuda
python continue_gail.py --source runs/baseline --out runs/gail_continued \
    --gpus "$experiment_gpu" --target-steps 294912
python summarize_continued.py --source runs/baseline --run runs/gail_continued
