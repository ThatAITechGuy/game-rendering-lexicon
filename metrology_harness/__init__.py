"""
Metrology Harness Package
=========================
Unified pure-Python computer vision, photogrammetry, 3D mesh geometry/clipping,
closed-loop reference comparison, and live Three.js metrology probe suite.

Exports are loaded defensively so individual submodules remain usable while
sibling modules are built or extended independently.
"""
from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, Dict, List, Optional

__version__ = "1.0.0"

_SUBMODULES = (
    "photo_video_metrology",
    "mesh_3d_clipping_and_geometry",
    "reference_comparator_and_loop",
    "live_threejs_probe",
)

AVAILABLE_MODULES: List[str] = []
_IMPORT_ERRORS: Dict[str, str] = {}

for _mod_name in _SUBMODULES:
    try:
        _mod = importlib.import_module(f".{_mod_name}", __name__)
        globals()[_mod_name] = _mod
        AVAILABLE_MODULES.append(_mod_name)
    except ImportError as _exc:
        _IMPORT_ERRORS[_mod_name] = str(_exc)

# Convenience top-level re-exports when available
photo_video_metrology: Optional[ModuleType]
mesh_3d_clipping_and_geometry: Optional[ModuleType]
reference_comparator_and_loop: Optional[ModuleType]
live_threejs_probe: Optional[ModuleType]

if "photo_video_metrology" in globals():
    analyze_photo = globals()["photo_video_metrology"].analyze_photo
    analyze_video = globals()["photo_video_metrology"].analyze_video


def __getattr__(name: str) -> Any:
    """Lazily resolve sibling submodules created after initial package import."""
    if name in _SUBMODULES:
        try:
            mod = importlib.import_module(f".{name}", __name__)
            globals()[name] = mod
            if name not in AVAILABLE_MODULES:
                AVAILABLE_MODULES.append(name)
            _IMPORT_ERRORS.pop(name, None)
            return mod
        except ImportError as exc:
            _IMPORT_ERRORS[name] = str(exc)
            raise AttributeError(
                f"Module {__name__}.{name} is not currently available: {exc}"
            ) from exc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "AVAILABLE_MODULES",
    "photo_video_metrology",
    "mesh_3d_clipping_and_geometry",
    "reference_comparator_and_loop",
    "live_threejs_probe",
    "analyze_photo",
    "analyze_video",
]
