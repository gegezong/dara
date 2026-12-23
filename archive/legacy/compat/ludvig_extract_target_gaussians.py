"""Compatibility entry point. The implementation lives in dara_extract_target_gaussians_legacy."""
import sys
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from applications.dara import dara_extract_target_gaussians_legacy as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
