"""fluidcraft: a GPU solver for incompressible flow, heat transfer and fluid-structure interaction with moving bodies.

Layers:

* ``fluidcraft.ref``   - pure-JAX reference layer; it defines correctness.
* ``fluidcraft.cases`` - validation and verification cases in the subpackages ``flows``, ``heat``, ``bodies`` and
  ``structures``, run by ``fluidcraft score`` (the JSON scorer, :mod:`fluidcraft.cli`); a repository checkout adds its solver checks (``tests/checks/``) and speed measurements
  (``tests/benchmarks/``) when run from its root folder.
"""

__version__ = "0.0.1"


def status(show: bool = True) -> dict:
    """What this installation can run: JAX version and backend, float64, the GPUs and their compute capability, and
    which of the five CUDA extension modules load (with the CMake option that builds a missing one). Prints the
    report when ``show`` and returns it as a dict; see :mod:`fluidcraft._status`."""
    from ._status import status as _status

    return _status(show)


def tier() -> dict:
    """The hardware tier of this machine and process (A: H200 class, B: another NVIDIA GPU, C: no NVIDIA GPU), with
    the device, whether the CUDA layer runs and which kernels of the 3D pressure solver (``kernels``: "fast" or
    "fallback"): :func:`fluidcraft.harness.tier.detect`."""
    from .harness.tier import detect

    return detect()
