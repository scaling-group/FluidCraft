"""CUDA performance layer: hot kernels registered as JAX primitives.

Every kernel mirrors a reference-layer function with the same arguments and
has forward, tangent and adjoint CUDA code, a batching rule that maps
``jax.vmap`` onto the kernel's environment axis, a JVP rule and a transpose
rule. The reference layer (:mod:`fluidcraft.ref`) is the judge:
``tests/suite/test_cuda_kernels.py`` runs the verification triad against it.

* :mod:`fluidcraft.cuda.kernels.bdim`     - kernel C, BDIM mixing (``ref.bdim.mix``)
* :mod:`fluidcraft.cuda.kernels.advect`   - kernel A, advection-diffusion predictor
* :mod:`fluidcraft.cuda.kernels.smoother` - kernel B, red-black Gauss-Seidel smoother

The compiled extension is optional: without it, or without a GPU, importing
this package still works and :func:`available` returns ``False``.
"""

from ._ext import available, unavailable_reason

__all__ = ["available", "unavailable_reason"]
