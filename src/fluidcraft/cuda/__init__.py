"""fluidcraft.cuda: the CUDA layer, state resident on the GPU.

The 2D step is C++ (``cuda/step2d``, extension ``_fluidcraft_step2d``); this package
builds its input buffers from the reference layer (immersion, Poisson weights,
the multigrid hierarchy of :func:`fluidcraft.ref.multigrid.make_vcycle`, boundary
data) and drives it.

The 3D modules (``step3d``, ``heat3d``, ``rigid3d``, ``deform3d``, ``swim3d``, ...) are imported on their own; the
names of the 2D step below load :mod:`.step2d` only when first used, so that a 3D run does not load the 2D step.
"""

import importlib

__all__ = ["Flow2D", "MovingBody2D"]


def __getattr__(name):
    if name in __all__:
        return getattr(importlib.import_module(".step2d", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
