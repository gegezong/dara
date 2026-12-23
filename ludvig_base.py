"""Compatibility import for the original shared scene utilities."""
import sys

import dara_base as _implementation

_implementation.LUDVIGBase = _implementation.DARABase
sys.modules[__name__] = _implementation
