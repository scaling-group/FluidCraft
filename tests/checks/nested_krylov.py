"""NK: Krylov methods for the composite Poisson problem on 2D and 3D nested grids (review R4).

Outer Krylov solvers around the multiplicative FAC V-cycle (and two additive variants)
(:func:`fluidcraft.ref.nested.make_fac`):

* ``fgmres``: right-preconditioned flexible GMRES(10) on the default operator (quadratic
  coarse-fine interpolation, not symmetric), the current default;
* ``bicgstab``: right-preconditioned BiCGStab on the same operator;
* ``pcg``: flexible preconditioned CG (Polak-Ribiere) on the symmetric two-point scheme
  (``interface="constant"``, D = -G^T), whose coarse-fine gradient is only first order
  (the accuracy cost on B1N is in B1NR);
* ``fgmres5``: FGMRES(5), half the Krylov vectors of FGMRES(10);
* ``fgmres_f32``, ``bicgstab_f32``: the FAC V-cycle in single precision (``precond_dtype``), as on the
  GPU; it is then not an exactly linear operator, which flexible GMRES tolerates by construction;
* ``fgmres_afac``, ``bicgstab_afac``: FGMRES(10) and BiCGStab with the additive composite preconditioner
  (:func:`fluidcraft.ref.nested.make_afac`: all levels' V-cycles at once, corrections summed); ``*_afac_sub``: the same with
  McCormick's subtraction of the coarsened patch problem (``precond="afac_sub"``).

:func:`solve_case` is one single solve from zero: a fixed right-hand side (:func:`right_hand_side`, the composite
divergence of a random field: four Fourier modes per component plus white noise of amplitude 0.1, restricted to the
live cells and made compatible), tolerances 1e-6 and 1e-10 (a traced argument, one compilation per grid and method).
Reported: iterations, operator and preconditioner applications, the true relative residual recomputed with the
composite operator, wall time (median, min and max of ``REPEATS`` runs after a warm-up run), whether the repeats are
bitwise identical, the temporary memory of the compiled solve (XLA memory analysis) in bytes and in composite
vectors, and the number of composite vectors the method keeps by construction. The tests run it on two-level
periodic boxes (:func:`_box`).
"""

from __future__ import annotations

import hashlib
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import nested
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells

METHODS = {
    "fgmres": {"method": "fgmres", "interface": "quadratic", "precond": "fac"},
    "fgmres5": {"method": "fgmres", "interface": "quadratic", "precond": "fac", "restart": 5},
    "fgmres_f32": {"method": "fgmres", "interface": "quadratic", "precond": "fac", "precond_dtype": "float32"},
    "bicgstab_f32": {"method": "bicgstab", "interface": "quadratic", "precond": "fac", "precond_dtype": "float32"},
    "bicgstab": {"method": "bicgstab", "interface": "quadratic", "precond": "fac"},
    "pcg": {"method": "pcg", "interface": "constant", "precond": "fac"},
    "fgmres_afac": {"method": "fgmres", "interface": "quadratic", "precond": "afac"},
    "bicgstab_afac": {"method": "bicgstab", "interface": "quadratic", "precond": "afac"},
    "fgmres_afac_sub": {"method": "fgmres", "interface": "quadratic", "precond": "afac_sub"},
    "bicgstab_afac_sub": {"method": "bicgstab", "interface": "quadratic", "precond": "afac_sub"},
}
# composite vectors each method keeps (the iterate and right-hand side included), from the code:
# fgmres: V (m + 1), Z (m), x, b, r/w, v0, v_next; bicgstab: x, b, r, rhat, p, v, s, t, y, z; pcg: x, b, r, p, z, z_old, A p
VECTORS = {"fgmres": 2 * 10 + 1 + 4 + 1, "fgmres5": 2 * 5 + 1 + 4 + 1, "bicgstab": 10, "pcg": 7}
VECTORS.update({"fgmres_f32": VECTORS["fgmres"], "bicgstab_f32": VECTORS["bicgstab"]})
VECTORS.update({"fgmres_afac": VECTORS["fgmres"], "bicgstab_afac": VECTORS["bicgstab"],
                "fgmres_afac_sub": VECTORS["fgmres"], "bicgstab_afac_sub": VECTORS["bicgstab"]})
TOLERANCES = (1e-6, 1e-10)
REPEATS = 5
MAXITER = 200


def _pdtype(cfg: dict):
    return jnp.float32 if cfg.get("precond_dtype") == "float32" else None


def _box(n: int, ndim: int, levels: int = 2, align: int = 8) -> nested.NestedGrid:
    boxes = [((n // 4,) * ndim, (n // 2,) * ndim)] * (levels - 1)
    return nested.nest(Grid.periodic_box(n, ndim), boxes, align=align)


def right_hand_side(nst: nested.NestedGrid, mu, seed: int = 0) -> list:
    """The composite divergence of a random field on the live cells, with zero volume-weighted mean there."""
    rng = np.random.default_rng(seed)
    lengths = nst.grids[-1].lengths
    v = []
    for l, g in enumerate(nst.grids):
        comps = []
        for d in range(g.ndim):
            x = nst.faces(l, d)
            f = np.zeros(g.shape)
            for _ in range(4):
                k = rng.integers(1, 4, size=g.ndim)
                phase = rng.uniform(0.0, 2.0 * np.pi)
                f = f + rng.normal() * np.cos(sum(2.0 * np.pi * k[e] * x[e] / lengths[e] for e in range(g.ndim)) + phase)
            f = f + 0.1 * rng.standard_normal(g.shape)
            comps.append(jnp.asarray(f))
        v.append(tuple(comps))
    v = nested.average_down(nst, v)
    div = nested.divergence(nst, v)
    live = [nested.valid_cells(nst, l) & ~np.asarray(dead_cells(mu[l])) for l in range(nst.levels)]
    vol = [m.astype(np.float64) * g.h ** g.ndim for m, g in zip(live, nst.grids)]
    total = sum(float(np.sum(w * np.asarray(d))) for w, d in zip(vol, div))
    mean = total / sum(float(np.sum(w)) for w in vol)
    return [jnp.asarray(np.where(m, np.asarray(d) - mean, 0.0)) for m, d in zip(live, div)]


def _digest(arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()[:16]


def _stored_vector_bytes(nst: nested.NestedGrid) -> int:
    return 8 * nst.stored()


def solve_case(name: str, nst: nested.NestedGrid, mu, rhs, method: str) -> dict:
    cfg = METHODS[method]

    def run(rhs, mu, tol):
        comp = nested.CompositeProjection(nst, mu, tol=tol, maxiter=MAXITER, method=cfg["method"], interface=cfg["interface"],
                                restart=cfg.get("restart", 10), precond_dtype=_pdtype(cfg),
                                precond=cfg["precond"])
        phi, k, rel = comp.solve(rhs)
        residual = [a - b for a, b in zip(rhs, comp.apply(phi))]
        true = jnp.sqrt(comp.dot(residual, residual) / comp.dot(rhs, rhs))
        return phi, k, rel, true

    tol0 = jnp.asarray(TOLERANCES[0])
    start = time.perf_counter()
    lowered = jax.jit(run).lower(rhs, mu, tol0)
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - start
    memory = {}
    try:
        ma = compiled.memory_analysis()
        memory = {"temp_bytes": int(ma.temp_size_in_bytes), "argument_bytes": int(ma.argument_size_in_bytes),
                  "output_bytes": int(ma.output_size_in_bytes)}
        memory["temp_vectors"] = memory["temp_bytes"] / _stored_vector_bytes(nst)
    except Exception as exc:  # memory analysis is backend dependent
        memory = {"error": repr(exc)}
    rows = []
    for tol in TOLERANCES:
        t = jnp.asarray(tol)
        out = jax.block_until_ready(compiled(rhs, mu, t))       # warm-up
        first = _digest(out[0])
        times, same = [], True
        for _ in range(REPEATS):
            s = time.perf_counter()
            out = jax.block_until_ready(compiled(rhs, mu, t))
            times.append(time.perf_counter() - s)
            same = same and _digest(out[0]) == first
        k = int(out[1])
        if cfg["method"] == "fgmres":
            cycles = max(1, math.ceil(k / cfg.get("restart", 10)))
            ops, pre = k + cycles, k + cycles
        elif cfg["method"] == "bicgstab":
            ops, pre = 2 * k + 1, 2 * k
        else:
            ops, pre = k + 1, k + 1
        rows.append({"tol": tol, "iterations": k, "operator_applications": ops,
                     "preconditioner_applications": pre, "reported_relative_residual": float(out[2]),
                     "true_relative_residual": float(out[3]), "ms_median": 1e3 * float(np.median(times)),
                     "ms_min": 1e3 * float(np.min(times)), "ms_max": 1e3 * float(np.max(times)),
                     "repeats": REPEATS, "repeats_bitwise_identical": bool(same), "digest": first})
    return {"grid": name, "method": method, **cfg, "compile_seconds": compile_seconds, "memory": memory,
            "vectors_kept": VECTORS[method], "solves": rows}
