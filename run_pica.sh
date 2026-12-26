#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
elif [ -f "$HOME/.venv/bin/activate" ]; then
  source "$HOME/.venv/bin/activate"
fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec python3 pica_live.py --voice-mode live --speaker pipewire "$@"
