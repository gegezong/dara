"""Compatibility entry point. The implementation lives in dara_clip."""
import sys
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import dara_clip as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _implementation.LUDVIGCLIP = _implementation.DARAClip
    sys.modules[__name__] = _implementation
