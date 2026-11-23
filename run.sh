#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Activate the project environment before calling this entry point.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.runtime/matplotlib}"
export HF_HOME="${HF_HOME:-$PWD/.runtime/huggingface}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
exec python experiment.py "$@"
