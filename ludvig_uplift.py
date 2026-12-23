"""Compatibility entry point. The implementation lives in dara_uplift."""
import sys

import dara_uplift as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _implementation.LUDVIGUplift = _implementation.DARAUplift
    sys.modules[__name__] = _implementation
