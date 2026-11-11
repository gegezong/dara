#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${DARA_PYTHON:-python}
exec "$python_bin" script/run_dara_pipeline.py --dataset scannet \
 --scene "${1:?scene}" --mode "${2:?mode}" --ray_absolute "${3:?tau_a}" \
 --run_tag "${4:?unique run tag}" "${@:5}"
