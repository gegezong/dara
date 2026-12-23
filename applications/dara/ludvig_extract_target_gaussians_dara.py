"""Compatibility entry point. The implementation lives in dara_extract_target_gaussians."""
import sys

if __package__:
    from . import dara_extract_target_gaussians as _implementation
else:
    import dara_extract_target_gaussians as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
