"""The layer a process runs on: the environment variable ``FLUIDCRAFT_BACKEND``.

* unset or ``cuda``: the CUDA extension modules are used where they load (``cuda`` also makes
  :func:`fluidcraft.status` say when the CUDA layer cannot run here);
* ``reference``: every CUDA extension module counts as absent, so every path takes the JAX reference layer (tier C
  of :func:`fluidcraft.tier`).

The extension loaders of ``fluidcraft.cuda`` and ``fluidcraft.cuda.kernels`` ask :func:`reference_forced` before they
import a module. Standard library only, so that every loader can import it.
"""

from __future__ import annotations

import os

ENV = "FLUIDCRAFT_BACKEND"
CHOICES = ("cuda", "reference")


_WARNED: set = set()


def requested() -> str | None:
    """``"cuda"``, ``"reference"`` or ``None`` (unset). Any other value counts as unset, with one warning per value
    (:func:`fluidcraft.status` names it too), so that no loader fails on it."""
    v = os.environ.get(ENV, "").strip().lower()
    if not v:
        return None
    if v not in CHOICES:
        if v not in _WARNED:
            _WARNED.add(v)
            import warnings

            warnings.warn(f"{ENV}={v!r} is not one of {', '.join(CHOICES)}: ignored", RuntimeWarning, stacklevel=2)
        return None
    return v


def reference_forced() -> bool:
    """Whether ``FLUIDCRAFT_BACKEND=reference`` asks for the reference layer only."""
    return requested() == "reference"


REASON = f"{ENV}=reference: the CUDA extension modules are not used (the JAX reference layer runs)"
