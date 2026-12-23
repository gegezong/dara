"""Compatibility entry point. The implementation lives in dara_uplift."""
import sys
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import dara_uplift as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _implementation.LUDVIGUplift = _implementation.DARAUplift
    sys.modules[__name__] = _implementation
