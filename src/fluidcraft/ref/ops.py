"""Second-order MAC operators on a uniform periodic grid (reference layer).

Velocity is a tuple with one array per direction; see :mod:`fluidcraft.ref.grid`
for where each component lives. Every operator is a pure function that reads
neighbours with ``jnp.roll``, so its adjoint is again a gather.
"""

from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp


def _next(a, axis: int):
    """``a[i + e_axis]``."""
    return jnp.roll(a, -1, axis=axis)


def _prev(a, axis: int):
    """``a[i - e_axis]``."""
    return jnp.roll(a, 1, axis=axis)


def divergence(u, h: float):
    """``(D u)[i] = sum_d (u_d[i + e_d] - u_d[i]) / h``, at the cell centres."""
    return sum(_next(u[d], d) - u[d] for d in range(len(u))) / h


def gradient(p, h: float):
    """``(G p)_d[i] = (p[i] - p[i - e_d]) / h``, at the lower ``d``-faces.

    On a periodic grid ``G = -D^T``, so ``D G`` is the symmetric
    ``(2n + 1)``-point Laplacian.
    """
    return tuple((p - _prev(p, d)) / h for d in range(p.ndim))


def laplacian(f, h: float):
    """Second-order Laplacian of one scalar component."""
    return sum(_next(f, d) + _prev(f, d) - 2.0 * f for d in range(f.ndim)) / (h * h)


def convection_central(u, h: float):
    """Conservative second-order central convection, ``N_d = sum_e d_e(u_e u_d)``.

    For component ``d`` the control volume is centred on ``u_d[i]``:

    * ``e == d``: the flux ``c**2``, with ``c = (u_d[i] + u_d[i + e_d]) / 2``,
      sits at the cell centres ``i`` and ``i - e_d``;
    * ``e != d``: the flux ``a * b`` sits on the lower ``e``-face of the control
      volume, with the advecting velocity ``a = (u_e[i] + u_e[i - e_d]) / 2``
      and the advected velocity ``b = (u_d[i] + u_d[i - e_e]) / 2``.

    The flux differences telescope, so ``sum_i N_d[i] = 0`` on a periodic grid.
    """
    n = len(u)
    out = []
    for d in range(n):
        ud = u[d]
        acc = jnp.zeros_like(ud)
        for e in range(n):
            if e == d:
                c = 0.5 * (ud + _next(ud, d))
                flux = c * c
                acc = acc + (flux - _prev(flux, d)) / h
            else:
                a = 0.5 * (u[e] + _prev(u[e], d))
                b = 0.5 * (ud + _prev(ud, e))
                flux = a * b
                acc = acc + (_next(flux, e) - flux) / h
        out.append(acc)
    return tuple(out)


def _median(a, b, c):
    return jnp.maximum(jnp.minimum(a, b), jnp.minimum(jnp.maximum(a, b), c))


def _face_central(up, c, dn):
    return 0.5 * (c + dn)


def _face_quick(up, c, dn):
    """Quadratic interpolation midway between ``c`` and ``dn`` through ``up``, ``c``, ``dn`` (QUICK)."""
    return 0.125 * (6.0 * c + 3.0 * dn - up)


def _face_quick_limited(up, c, dn):
    """QUICK kept between ``c`` and the bound ``median(10 c - 9 up, c, dn)``: no new extremum at the face."""
    return _median(_face_quick(up, c, dn), c, _median(10.0 * c - 9.0 * up, c, dn))


def _face_upwind1(up, c, dn):
    return c


def _face_weno3(up, c, dn, eps):
    """QUICK with WENO-Z weights: the two two-point candidates ``q0 = (3 c - up) / 2`` and ``q1 = (c + dn) / 2``
    with QUICK's linear weights ``1/4`` and ``3/4``, made nonlinear by ``alpha_k = d_k (1 + tau / (beta_k + eps))``
    (``beta0 = (c - up)^2``, ``beta1 = (dn - c)^2``, ``tau = |beta0 - beta1|``). On smooth data the weights differ
    from the linear ones by O(h) and the value is QUICK's up to O(h^3); at a jump the candidate across it drops out."""
    q0 = 1.5 * c - 0.5 * up
    q1 = 0.5 * (c + dn)
    b0 = (c - up) * (c - up)
    b1 = (dn - c) * (dn - c)
    tau = jnp.abs(b0 - b1)
    a0 = 0.25 * (1.0 + tau / (b0 + eps))
    a1 = 0.75 * (1.0 + tau / (b1 + eps))
    return (a0 * q0 + a1 * q1) / (a0 + a1)


def convection_weno3(u, h: float):
    """Conservative convection with the advected value of :func:`_face_weno3`, ``eps = h^2`` (velocities of order
    one in the units of the grid); otherwise :func:`make_convection_upwind`."""
    eps = h * h
    return make_convection_upwind(lambda up, c, dn: _face_weno3(up, c, dn, eps))(u, h)


def make_convection_upwind(face_value):
    """Conservative convection with an upwind-biased advected value (``_face_quick``: the default scheme).

    The fluxes sit where those of :func:`convection_central` sit and the advecting velocity is the
    same average; only the advected value at the flux point changes: ``face_value(up, c, dn)``
    from the two neighbours ``c`` (upwind) and ``dn`` (downwind) of the flux point along the flux
    direction and the next one upwind, ``up``, the upwind side chosen by the sign of the
    advecting velocity. With ``_face_central`` this is :func:`convection_central` up to rounding.
    The flux differences telescope as before.
    """

    def convection(u, h: float):
        n = len(u)
        out = []
        for d in range(n):
            ud = u[d]
            acc = jnp.zeros_like(ud)
            for e in range(n):
                if e == d:
                    hi = _next(ud, d)                      # flux at the cell centre i, between u_d[i] and u_d[i + e_d]
                    a = 0.5 * (ud + hi)
                    b = jnp.where(a >= 0.0, face_value(_prev(ud, d), ud, hi), face_value(_next(hi, d), hi, ud))
                    flux = a * b
                    acc = acc + (flux - _prev(flux, d)) / h
                else:
                    lo = _prev(ud, e)                      # flux on the lower e-face, between u_d[i - e_e] and u_d[i]
                    a = 0.5 * (u[e] + _prev(u[e], d))
                    b = jnp.where(a >= 0.0, face_value(_prev(lo, e), lo, ud), face_value(_next(ud, e), ud, lo))
                    flux = a * b
                    acc = acc + (_next(flux, e) - flux) / h
            out.append(acc)
        return tuple(out)

    return convection


# Convection schemes by name: second-order central, the same in flux form, third-order upwind-biased
# (QUICK), QUICK with a limiter, first-order upwind, and QUICK with WENO-Z weights (level-3 option, cases/weno3).
CONVECTION = {
    "central": convection_central,
    "central_flux": make_convection_upwind(_face_central),
    "quick": make_convection_upwind(_face_quick),
    "quick_limited": make_convection_upwind(_face_quick_limited),
    "upwind1": make_convection_upwind(_face_upwind1),
    "weno3": convection_weno3,
}

# The scheme of every step, bench and device solver that is built without naming one. This is
# the one definition:
# the fast layer (fluidcraft.cuda.schemes) and the benches (fluidcraft.cases.common.convection_scheme) resolve through
# :func:`convection_name`. Read it through the functions below, never by importing the value.
DEFAULT_CONVECTION = "quick"


def convection_name(spec=None) -> str:
    """The scheme name of ``spec``: ``None`` is the current default, a name is checked and returned."""
    name = DEFAULT_CONVECTION if spec is None else spec
    if not isinstance(name, str) or name not in CONVECTION:
        raise ValueError(f"convection must be one of {tuple(CONVECTION)}, got {spec!r}")
    return name


def convection(spec=None):
    """The operator ``convection(u, h)`` of ``spec``, on a periodic grid.

    ``None``: the default scheme; a name: ``CONVECTION[name]`` (``"central"`` is
    :func:`convection_central` itself); an operator is returned as it is. The steps resolve when
    they are built. On a grid with bounded directions use
    :func:`fluidcraft.ref.boundary.convection_for`, which keeps the wide stencils off the ghost layers.
    """
    if callable(spec):
        return spec
    return CONVECTION[convection_name(spec)]


@contextlib.contextmanager
def default_convection(name: str):
    """Override the default scheme for a block of code: ``with ops.default_convection("central"): ...``.

    Steps resolve the default when they are built, so everything built inside the block has the
    scheme ``name`` and keeps it afterwards; nothing built outside is touched. It serves runs that
    reproduce results recorded with another default (``fluidcraft --convection central``).
    """
    global DEFAULT_CONVECTION
    if name not in CONVECTION:
        raise ValueError(f"convection must be one of {tuple(CONVECTION)}, got {name!r}")
    before = DEFAULT_CONVECTION
    DEFAULT_CONVECTION = name
    try:
        yield
    finally:
        DEFAULT_CONVECTION = before


def fixed_sum(x, axis=None):
    """Sum in a fixed pairwise order, independent of how the compiler tiles a reduction.

    The summed direction (all elements when ``axis`` is None) is padded with
    zeros to a power of two and folded in halves with elementwise adds, so
    the summation tree is part of the program: the same on every device and
    every compilation (Reductions in fixed logical blocks, in a
    fixed order). A plain ``jnp.sum`` left the order to XLA, and two
    compilations of the multigrid-preconditioned CG differed in the last bits.
    """
    if axis is None:
        x, axis = x.ravel(), 0
    n = x.shape[axis]
    size = 1 << max(0, (n - 1).bit_length())
    if size != n:
        pad = [(0, 0)] * x.ndim
        pad[axis] = (0, size - n)
        x = jnp.pad(x, pad)
    while x.shape[axis] > 1:
        half = x.shape[axis] // 2
        x = (jax.lax.slice_in_dim(x, 0, half, axis=axis)
             + jax.lax.slice_in_dim(x, half, 2 * half, axis=axis))
    return jnp.squeeze(x, axis=axis)


# --------------------------------------------------------------------------- 1D integration

def prefix_sum(x):
    """Inclusive prefix sum along the last axis in a fixed order (Hillis-Steele doubling).

    Each output is a sum over a tree fixed by the program, independent of how
    the compiler tiles a scan, as :func:`fixed_sum` is for sums.
    """
    n = x.shape[-1]
    k = 1
    while k < n:
        lead = jnp.zeros(x.shape[:-1] + (k,), dtype=x.dtype)
        x = x + jnp.concatenate([lead, x[..., :-k]], axis=-1)
        k *= 2
    return x


def cumulative_trapezoid(f, s):
    """``F_i = int_{s_0}^{s_i} f ds`` by the trapezoidal rule on the points ``s`` (last axis of ``f``)."""
    inc = 0.5 * (f[..., 1:] + f[..., :-1]) * (s[1:] - s[:-1])
    lead = jnp.zeros(f.shape[:-1] + (1,), dtype=f.dtype)
    return jnp.concatenate([lead, prefix_sum(inc)], axis=-1)
