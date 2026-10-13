"""Process-local batch adapter for the prospectively fixed PST study.

The frozen original routine failed before its first forward because the direct
surface model has no batch method. Add only the existing batch helper; retain
its single-sample forward, class, parameters, state keys and frozen train loop.
"""
from .asep_surface_batch import forward_surface_batch
from .asep_surface_models import SurfSurfaceModel


def install_batch_adapter():
    existing = getattr(SurfSurfaceModel, "forward_batch", None)
    if existing is not None and existing is not forward_surface_batch:
        raise RuntimeError("A different surface batch adapter is already installed")
    SurfSurfaceModel.forward_batch = forward_surface_batch
    return SurfSurfaceModel
