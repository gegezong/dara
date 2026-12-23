"""Compatibility import for the original shared scene utilities."""
import sys
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import dara_base as _implementation

_implementation.LUDVIGBase = _implementation.DARABase
sys.modules[__name__] = _implementation
