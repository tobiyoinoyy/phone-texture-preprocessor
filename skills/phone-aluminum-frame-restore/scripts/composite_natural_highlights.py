#!/usr/bin/env python3
"""Compatibility CLI & skill shim delegating to phone_texture._engines.composite_natural_highlights."""
from pathlib import Path as _Path
import sys as _sys
import types as _types

_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

from phone_texture._engines import composite_natural_highlights as _impl  # noqa: E402

_SKIP = frozenset(("__name__", "__file__", "__package__", "__spec__", "__loader__", "__cached__", "__class__"))
globals().update({k: v for k, v in vars(_impl).items() if k not in _SKIP})


class _EngineShim(_types.ModuleType):
    def __getattr__(self, name):
        return getattr(_impl, name)

    def __setattr__(self, name, value):
        if name not in _SKIP:
            setattr(_impl, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name not in _SKIP and hasattr(_impl, name):
            delattr(_impl, name)
        if name in self.__dict__:
            super().__delattr__(name)


if __name__ != "__main__":
    _self = _sys.modules.get(__name__)
    if _self is not None:
        _self.__class__ = _EngineShim
else:
    raise SystemExit(_impl.main())
