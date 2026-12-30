#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${DARA_PYTHON:-python}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
export MAX_JOBS=${MAX_JOBS:-2}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD${PYTHONPATH:+:$PYTHONPATH}"
(cd gaussiansplatting/submodules/diff-gaussian-rasterization && "$python_bin" setup.py build_ext --inplace)
"$python_bin" - <<'PY'
import json,torch
import diff_gaussian_rasterization as d
from utils.dara_artifacts import EXTENSION, compiled_source_hashes, file_hash
(EXTENSION/'build/strict_build.json').write_text(json.dumps(dict(sources=compiled_source_hashes(),binary_sha256=file_hash(d._C.__file__),torch=torch.__version__,cuda=torch.version.cuda),indent=2)+'\n')
print('Built strict extension:',d._C.__file__)
PY
