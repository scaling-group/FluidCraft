"""D1: the 3D Poisson solver in CUDA (``fluidcraft.cuda.poisson3d``) against the reference layer.

Problem: ``D(mu G x) = rhs`` on the periodic box ``[0, 2 pi)^3`` with ``n^3`` cells, either
unit weights ("box") or the BDIM ``mu0`` of a sphere of diameter ``n / 4`` cells at the
centre ("sphere", ``kern0(d / h)``, eps = 1 cell, dead cells inside). The right-hand side
is the divergence of ``mu0 v`` for a smooth random face field ``v`` (four Fourier modes per
component, wavenumbers up to 3) plus white noise of amplitude 0.1, so it vanishes on dead
cells and has zero mean, as after a BDIM predictor.

:func:`run_case` solves one case (V-cycle float64 or float32, full or windowed hierarchy, optional tail matrix,
kernel variant) twice: the two solves must agree bitwise (solution, iterations, residual; the solution's sha256 is
reported). float64: same CG iterations as :func:`fluidcraft.ref.poisson.solve_weighted` with
:func:`fluidcraft.ref.multigrid.make_vcycle`, solution within 1e-14 (max norm, relative). float32: same iterations
as ``make_vcycle_single``, true relative residual within the tolerance. :func:`check_pre` checks the fine
pre-smoothing kernel alone (float32 input) against the reference arithmetic. The tests run them.
"""

from __future__ import annotations

import hashlib
import time

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import multigrid as mg
from fluidcraft.ref import ops
from fluidcraft.ref.poisson import dead_cells, solve_weighted

FP64_TOL = 1e-14     # float64 V-cycle: max-norm relative difference to the reference solve


# --------------------------------------------------------------------------- problem

def kern0_np(x):
    """:func:`fluidcraft.ref.bdim.kern0` in numpy."""
    s = np.clip(x, -1.0, 1.0)
    k = 0.5 + 0.5 * s + 0.5 * np.sin(np.pi * s) / np.pi
    return np.where(x <= -1.0, 0.0, np.where(x >= 1.0, 1.0, k))


def grid_h(n):
    return 2.0 * np.pi / n


def weights(shape, geometry: str, eps_cells: float = 1.0):
    """Face weights ``mu[d]`` (lower faces) of the case; the sphere has diameter n0 / 4 cells."""
    shape = tuple(int(s) for s in shape)
    h = grid_h(shape[0])
    if geometry == "box":
        return tuple(np.ones(shape) for _ in range(3)), h
    if geometry != "sphere":
        raise ValueError(geometry)
    centre = [s * h / 2.0 for s in shape]
    radius = shape[0] / 8.0 * h
    mu = []
    for d in range(3):
        c = [(np.arange(s) + (0.0 if e == d else 0.5)) * h - centre[e] for e, s in enumerate(shape)]
        r = np.sqrt(c[0][:, None, None] ** 2 + c[1][None, :, None] ** 2 + c[2][None, None, :] ** 2)
        mu.append(kern0_np((r - radius) / (eps_cells * h)))
    return tuple(mu), h


def right_hand_side(mu, h, seed: int = 0, noise: float = 0.1):
    """``D(mu v)`` for a smooth random face field plus white noise (zero on dead cells)."""
    rng = np.random.default_rng(seed)
    shape = mu[0].shape
    rhs = np.zeros(shape)
    for d in range(3):
        c = [(np.arange(s) + (0.0 if e == d else 0.5)) * h for e, s in enumerate(shape)]
        v = noise * rng.standard_normal(shape)
        for _ in range(4):
            k = rng.integers(-3, 4, size=3)
            while not k.any():
                k = rng.integers(-3, 4, size=3)
            phase, amp = rng.uniform(0.0, 2.0 * np.pi), rng.normal()
            v += amp * np.sin(k[0] * c[0][:, None, None] + k[1] * c[1][None, :, None]
                              + k[2] * c[2][None, None, :] + phase)
        f = mu[d] * v
        rhs += np.roll(f, -1, axis=d) - f
    return rhs / h


def true_relres(x, rhs, mu, h):
    """``|rhs - A x| / |rhs|`` with ``A = D(mu G .) - c dead`` (float64, numpy)."""
    dead = np.asarray(dead_cells(tuple(jnp.asarray(m) for m in mu)))
    c = 6.0 / (h * h)
    ax = np.zeros_like(x)
    for d in range(3):
        flux = mu[d] * (x - np.roll(x, 1, axis=d)) / h
        ax += (np.roll(flux, -1, axis=d) - flux) / h
    ax -= c * np.where(dead, x, 0.0)
    return float(np.linalg.norm(rhs - ax) / np.linalg.norm(rhs))


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b)) / (scale if scale > 0.0 else 1.0))


def _rel2(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def _sha(x) -> str:
    """sha256 of the array's bytes in C order: bitwise comparisons across runs, nodes and commits."""
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


_REF_CACHE: dict = {}


def _reference(rhs, mu, h, tol, cycle, key=None):
    """The reference solve (cached by ``key``: the variants of one case share it)."""
    if key is not None and key in _REF_CACHE:
        return _REF_CACHE[key]
    mu_j = tuple(jnp.asarray(m) for m in mu)
    pre = mg.make_vcycle(mu_j, h) if cycle == "f64" else mg.make_vcycle_single(mu_j, h)
    t0 = time.perf_counter()
    x, k, rel = solve_weighted(jnp.asarray(rhs), mu_j, h, tol=tol, precond=pre)
    x = np.asarray(x)
    out = (x, int(k), float(rel), time.perf_counter() - t0)
    if key is not None:
        _REF_CACHE[key] = out
    return out


def ref_presmooth(mu, h, g):
    """Two red-black sweeps from zero, the residual and its restriction (make_vcycle, level 0)."""
    mu = tuple(jnp.asarray(m) for m in mu)
    g = jnp.asarray(g, dtype=jnp.float64)
    dead = dead_cells(mu)
    c = 6.0 / (h * h)

    def apply0(x):
        flux = tuple(m * gr for m, gr in zip(mu, ops.gradient(x, h)))
        return -ops.divergence(flux, h) + c * jnp.where(dead, x, 0.0)

    diag = jnp.where(dead, c, sum(m + jnp.roll(m, -1, axis=d) for d, m in enumerate(mu)) / (h * h))
    red, black = mg._colours(g.shape, jnp.float64)
    x = jnp.zeros_like(g)
    for _ in range(2):
        for col in (red, black):
            x = x + col * (g - apply0(x)) / diag
    r = jnp.where(dead, 0.0, g - apply0(x))
    coarse = tuple(s // 2 for s in g.shape)
    return np.asarray(x), np.asarray(mg.restrict(r, coarse))


# --------------------------------------------------------------------------- kernel variants

# Kernel variants of the CUDA solver. A variant is the
# buffer "opt" uploaded after construction (float64 entries, read by cuda/poisson3d/src/solver.cu,
# struct Opt: fine pre kernel, fine post kernel, tile width of the strip kernels, ...); the
# solver prepares itself again. "a" uploads nothing: the baseline kernels, the default.
VARIANTS = {
    "a": None,
    "p": [1, 0, 32],     # strip pre2 (32 x 32 tiles), A post
    "q": [0, 1, 32],     # A pre, strip post2
    "s": [1, 1, 32],     # strip pre2 and post2
    "s64": [1, 1, 64],   # strip pre2 on 64 x 32 tiles, post2
    "c": [1, 1, 32, 1],  # strip kernels and the factorized coarse kernels (arithmetic change)
    "f": [1, 1, 32, 0, 1],   # strip kernels, first iteration without the reads of x = 0 and z_old (same bits as "s")
    "cf": [1, 1, 32, 1, 1],  # "c" and "f"
    "s2": [1, 1, 32, 0, 0, 2],   # strip kernels, march unrolled by 2 (smaller code), same bits as "s"
    "f2": [1, 1, 32, 0, 1, 2],   # "s2" and "f"
    "cf2": [1, 1, 32, 1, 1, 2],  # "s2", "c" and "f"
}


def make_solver(mu, h, variant: str = "a", **kw):
    """:class:`fluidcraft.cuda.poisson3d.Poisson3D` with the kernels of ``variant``."""
    from fluidcraft.cuda import poisson3d as p3

    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
    solver = p3.Poisson3D(mu, h, **kw)
    opt = VARIANTS[variant]
    if opt is not None:
        solver.s.set("opt", np.asarray(opt, dtype=np.float64))
    return solver


# --------------------------------------------------------------------------- device against reference

def run_case(name, shape, geometry, cycle, mode, tol, tail, variant: str = "a"):
    mu, h = weights(shape, geometry)
    rhs = right_hand_side(mu, h)
    dtype = np.float64 if cycle == "f64" else np.float32
    t0 = time.perf_counter()
    solver = make_solver(mu, h, variant, mg_dtype=dtype, tol=tol, mode=mode, tail_level=tail)
    setup = time.perf_counter() - t0
    x1, k1, rel1 = solver.solve(rhs)
    x2, k2, rel2 = solver.solve(rhs)
    h1, h2 = _sha(x1), _sha(x2)
    repeat = bool(h1 == h2 and np.array_equal(x1.view(np.uint64), x2.view(np.uint64)) and k1 == k2
                  and rel1 == rel2)
    key = (tuple(shape), geometry, cycle, tol)
    xr, kr, relr, tref = _reference(rhs, mu, h, tol, cycle, key)
    out = {"shape": list(shape), "geometry": geometry, "cycle": cycle, "mode": mode, "tol": tol,
           "tail_level": tail, "variant": variant, "cuda_iterations": k1, "ref_iterations": kr,
           "cuda_relres": rel1, "ref_relres": relr, "true_relres": true_relres(x1, rhs, mu, h),
           "rel_max": _rel(x1, xr), "rel_l2": _rel2(x1, xr),
           "rel_max_mean_removed": _rel(x1 - x1.mean(), xr - xr.mean()),
           "repeat_bitwise": repeat, "sha256": h1, "sha256_repeat": h2,
           "setup_s": setup, "ref_s": tref, "describe": solver.describe()}
    if cycle == "f64":
        out["passed"] = bool(repeat and k1 == kr and out["rel_max"] <= FP64_TOL)
    else:
        xr64, kr64, _, _ = _reference(rhs, mu, h, tol, "f64", (tuple(shape), geometry, "f64", tol))
        out["ref_f64_iterations"] = kr64
        out["rel_max_to_f64_ref"] = _rel(x1, xr64)
        out["passed"] = bool(repeat and k1 == kr and out["true_relres"] <= tol and rel1 <= tol)
    return out


def check_pre(shape, geometry, variant: str = "a"):
    """The fine pre-smoothing kernel with float32 input (D1's microbenchmark kernel)."""
    mu, h = weights(shape, geometry)
    g = right_hand_side(mu, h, seed=1)
    solver = make_solver(mu, h, variant, mg_dtype=np.float32, mode="window")
    s = solver.s
    s.set("g32", np.ascontiguousarray(g.astype(np.float32)))
    s.bench_pre(1, 0)
    x1 = s.get_f32("xmg", list(shape))
    c1 = s.get_f32("g1", [n // 2 for n in shape])
    s.bench_pre(3, 0)
    x2 = s.get_f32("xmg", list(shape))
    c2 = s.get_f32("g1", [n // 2 for n in shape])
    xr, cr = ref_presmooth(mu, h, g.astype(np.float32).astype(np.float64))
    out = {"shape": list(shape), "geometry": geometry, "variant": variant,
           "repeat_bitwise": bool(np.array_equal(x1.view(np.uint32), x2.view(np.uint32))
                                  and np.array_equal(c1.view(np.uint32), c2.view(np.uint32))),
           "x_rel_max": _rel(x1, xr), "restricted_rel_max": _rel(c1, cr),
           "sha256_x": _sha(x1), "sha256_restricted": _sha(c1)}
    out["passed"] = bool(out["repeat_bitwise"] and out["x_rel_max"] < 1e-5 and out["restricted_rel_max"] < 1e-5)
    return out
