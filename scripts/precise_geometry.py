"""Compatibility shim; canonical engine lives in phone_texture._engines.precise_geometry."""
from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

from phone_texture._engines import precise_geometry as _impl  # noqa: E402

_sys.modules[__name__] = _impl
