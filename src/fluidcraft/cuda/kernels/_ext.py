"""The compiled extension ``_fluidcraft_kernels`` and its XLA FFI targets.

The extension is built from ``cuda/`` with CMake
and found on ``sys.path``. Nothing here fails on a machine without it: the
kernels are simply unavailable there.
"""

from __future__ import annotations

import functools
import importlib

import jax

from ... import _backend


@functools.cache
def extension():
    """The module ``_fluidcraft_kernels``, or ``None`` when it is not built."""
    if _backend.reference_forced():
        return None
    try:
        return importlib.import_module("_fluidcraft_kernels")
    except ImportError:
        return None


@functools.cache
def gpu_present() -> bool:
    """Whether JAX has a CUDA device."""
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def available() -> bool:
    """Whether the CUDA kernels can run here: the extension is built and a GPU is present."""
    return extension() is not None and gpu_present()


def unavailable_reason() -> str:
    if _backend.reference_forced():
        return _backend.REASON
    if extension() is None:
        return "the CUDA extension _fluidcraft_kernels is not built (cmake -S cuda -B build)"
    if not gpu_present():
        return "no CUDA device"
    return ""


@functools.cache
def register_targets() -> None:
    """Register every FFI handler of the extension with XLA, once per process."""
    ext = extension()
    if ext is None or not gpu_present():
        raise RuntimeError(f"fluidcraft CUDA kernels unavailable: {unavailable_reason()}")
    for name, capsule in ext.registrations().items():
        jax.ffi.register_ffi_target(name, capsule, platform="CUDA")
