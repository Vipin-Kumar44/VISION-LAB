"""Algorithm packages. ``load_all`` registers the catalog and every implemented algorithm."""
from __future__ import annotations

from ..core.registry import registry

_loaded = False


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    from .catalog import build_catalog
    build_catalog()                       # planned entries first ...
    from .filtering.gaussian_blur import GaussianBlur
    registry.register(GaussianBlur())     # ... implemented ones replace them
    import importlib
    for mod in ("fundamentals", "filters", "edges", "segmentation", "morphology", "enhancement", "geometry",
                "frequency", "features", "detection", "cnn", "stitching", "stepping"):
        try:
            importlib.import_module(f"{__package__}.{mod}")
        except ModuleNotFoundError as e:   # a not-yet-written group is simply absent
            if e.name != f"{__package__}.{mod}":
                raise
    from ..core.steps import apply_to_registry
    apply_to_registry()
    _loaded = True
