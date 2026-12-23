"""Compatibility entry point. The implementation lives in dara_clip."""
import sys

import dara_clip as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _implementation.LUDVIGCLIP = _implementation.DARAClip
    sys.modules[__name__] = _implementation
