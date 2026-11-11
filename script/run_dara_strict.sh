#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# LERF wrapper; all protocol/threshold choices remain explicit.
# Additional arguments: --smoke, --support_drop_fraction .25, --pixel_cache PATH
python_bin=${DARA_PYTHON:-python}
exec "$python_bin" script/run_dara_pipeline.py --dataset lerf \
 --scene "${1:?scene}" --mode "${2:?mode}" --ray_threshold "${3:?tau_r}" \
 --ray_absolute "${4:?tau_a}" --core_coverage "${5:?kappa}" \
 --protocol "${6:?2d or 3d}" --run_tag "${7:?unique run tag}" "${@:8}"
