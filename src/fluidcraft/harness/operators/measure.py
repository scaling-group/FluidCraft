"""Measurements behind the level-3 gates (:mod:`fluidcraft.harness.operators.gates`), for an option of an operator slot.

Every function takes the option by name, imports the solver only when it runs, and returns plain numbers (lists,
dicts of floats), so that a gate report can store them. The reference layer is the judge: orders are measured
against exact derivatives and exact solutions, the device against the reference step.

Convection slot (``fluidcraft.ref.ops.CONVECTION``):

* :func:`operator_order` - the truncation error of the operator ``N(u)`` alone on a smooth periodic field, against
  ``sum_e d_e(u_e u_d)`` computed by automatic differentiation at the points where ``u_d`` lives, over a ladder of
  grids; root-mean-square and maximum norms over all components;
* :func:`random_field` - a held-out manufactured field: a few Fourier modes per component with random wave
  vectors, amplitudes, phases and a random mean (so both signs of every advecting velocity occur), on a box with
  a different number of cells along every axis;
* :func:`step_order` - the whole periodic step (``fluidcraft.ref.stepper.make_step``) against the exact
  Taylor-Green (2D) and ABC (3D) solutions in space, and by self-convergence in time (case B1's functions);
* :func:`triad` - the tangent and the adjoint of the reference operator: JVP against central finite
  differences, and the dot-product test of the VJP;
* :func:`determinism` - the jitted periodic step run twice (bitwise), and under ``jax.vmap`` against single runs;
* :func:`device_rhs` and :func:`device_lockstep` - the 3D core on the GPU against the reference
  (``fluidcraft.harness.operators.device_check3d``), the lockstep from a random initial state of the gate's seed;
* :func:`operator_cost` - the time of one call of the operator, median of three.
"""

from __future__ import annotations

import math
import time

import numpy as np

TWO_PI = 2.0 * math.pi


def _orders(errors) -> list[float]:
    e = np.asarray(errors, dtype=float)
    return [float(np.log2(e[k] / e[k + 1])) if e[k + 1] > 0.0 else float("inf") for k in range(len(e) - 1)]


# ------------------------------------------------------------------------------------------- manufactured fields

def fixed_field(ndim: int):
    """A smooth periodic velocity on the ``2 pi`` box (both signs of every component occur)."""
    import jax.numpy as jnp

    if ndim == 2:
        return (lambda x: jnp.sin(x[0]) * jnp.cos(x[1]) + 0.5,
                lambda x: -jnp.cos(x[0]) * jnp.sin(2.0 * x[1]) + 0.3 * jnp.sin(2.0 * x[0]))
    return (lambda x: jnp.sin(x[0]) * jnp.cos(x[1]) * jnp.cos(x[2]) + 0.4,
            lambda x: -jnp.cos(x[0]) * jnp.sin(2.0 * x[1]) * jnp.cos(x[2]) + 0.3 * jnp.sin(x[2]),
            lambda x: 0.5 * jnp.cos(x[0] + x[1]) * jnp.sin(x[2]) - 0.2)


def random_field(rng: np.random.Generator, ndim: int, modes: int = 3, kmax: int = 2):
    """A held-out manufactured field: ``(functions, lengths, base_cells)``.

    The box has ``base_cells[d]`` cells of the base spacing ``2 pi / 16`` along axis ``d``, all different
    (between 12 and 21), so a swapped axis or a wrong length shows. Component ``d`` is
    ``m_d + sum_k a_k sin(2 pi (k . x / L) + phi_k)`` with ``modes`` terms, integer wave numbers in
    ``[-kmax, kmax]`` per axis (not all zero), amplitudes ``N(0, 1) / (1 + |k|)``, phases in ``[0, 2 pi)`` and a
    mean ``m_d`` in ``[-0.5, 0.5]``.
    """
    import jax.numpy as jnp

    base = rng.choice(np.arange(12, 22), size=ndim, replace=False).astype(int)
    h0 = TWO_PI / 16.0
    lengths = tuple(float(n * h0) for n in base)
    comps = []
    for _ in range(ndim):
        ks = []
        while len(ks) < modes:
            k = rng.integers(-kmax, kmax + 1, size=ndim)
            if np.any(k != 0):
                ks.append(k)
        amp = [float(rng.standard_normal() / (1.0 + np.linalg.norm(k))) for k in ks]
        phase = [float(rng.uniform(0.0, TWO_PI)) for _ in ks]
        mean = float(rng.uniform(-0.5, 0.5))
        waves = [tuple(TWO_PI * float(k[d]) / lengths[d] for d in range(ndim)) for k in ks]

        def comp(x, waves=waves, amp=amp, phase=phase, mean=mean):
            out = mean
            for w, a, p in zip(waves, amp, phase):
                out = out + a * jnp.sin(sum(w[d] * x[d] for d in range(len(w))) + p)
            return out

        comps.append(comp)
    spec = {"base_cells": [int(n) for n in base], "lengths": list(lengths), "modes": modes, "kmax": kmax}
    return tuple(comps), spec


def _sample(funcs, grid):
    """The velocity on its faces and the exact ``sum_e d_e(u_e u_d)`` there."""
    import jax
    import jax.numpy as jnp

    n = grid.ndim
    u, exact = [], []
    for d in range(n):
        pts = [jnp.asarray(c).ravel() for c in grid.faces(d)]
        x = jnp.stack(pts, axis=1)
        u.append(jax.vmap(lambda p, f=funcs[d]: f(p))(x).reshape(grid.shape))

        def div_flux(p, d=d):
            return sum(jax.grad(lambda q, e=e: funcs[e](q) * funcs[d](q))(p)[e] for e in range(n))

        exact.append(jax.vmap(div_flux)(x).reshape(grid.shape))
    return tuple(u), tuple(exact)


def _norms(numeric, exact):
    diffs = np.concatenate([(np.asarray(a) - np.asarray(b)).ravel() for a, b in zip(numeric, exact)])
    return float(np.sqrt(np.mean(diffs * diffs))), float(np.max(np.abs(diffs)))


def operator_order(option, ndim: int, levels, funcs=None, base_cells=None, lengths=None) -> dict:
    """Truncation error of the convection operator ``option`` (a name of ``ops.CONVECTION`` or an operator).

    ``levels``: refinement levels ``j``; the grid has ``base_cells * 2**j`` cells (default: ``16 * 2**j`` per axis
    on the ``2 pi`` box with :func:`fixed_field`). Returns the errors per grid and the observed orders.
    """
    from ...ref import ops
    from ...ref.grid import Grid

    conv = ops.convection(option)
    funcs = fixed_field(ndim) if funcs is None else funcs
    base = [16] * ndim if base_cells is None else list(base_cells)
    rows = []
    for j in levels:
        cells = tuple(int(b) * 2 ** j for b in base)
        h = (TWO_PI if lengths is None else lengths[0]) / (base[0] * 2 ** j)
        grid = Grid(shape=cells, h=h)
        u, exact = _sample(funcs, grid)
        l2, linf = _norms(conv(u, grid.h), exact)
        rows.append({"cells": list(cells), "h": h, "l2": l2, "linf": linf})
    return {"option": option if isinstance(option, str) else getattr(option, "__name__", "operator"),
            "ndim": ndim, "rows": rows,
            "orders": {"l2": _orders([r["l2"] for r in rows]), "linf": _orders([r["linf"] for r in rows])}}


def heldout_order(option, rng: np.random.Generator, ndim: int, levels) -> dict:
    """:func:`operator_order` on a field of :func:`random_field` drawn from ``rng``."""
    funcs, spec = random_field(rng, ndim)
    out = operator_order(option, ndim, levels, funcs=funcs, base_cells=spec["base_cells"], lengths=spec["lengths"])
    out["field"] = spec
    return out


# ------------------------------------------------------------------------------------------- the whole step

def step_order(option, quick: bool = False) -> dict:
    """The periodic step with ``convection=option`` against exact solutions (case B1's measurements).

    Space: 2D Taylor-Green (nu 0.01, t 1, cfl 0.25) on 16..256 cells and 3D ABC (nu 0.05, t 0.5) on 16..64
    (``quick``: 16..64 and 8..32 at half the time); time: 2D Taylor-Green on 64 cells (nu 0.1, t 1),
    40..320 steps against 2560 (``quick``: 32 cells, 20..80 against 640, t 0.5).
    """
    from fluidcraft.cases.flows import taylor_green_abc

    if quick:
        s2 = taylor_green_abc.spatial_convergence(2, (16, 32, 64), nu=0.01, t_end=0.5, cfl=0.25, convection=option)
        t2 = taylor_green_abc.temporal_convergence(2, 32, nu=0.1, t_end=0.5, steps=(20, 40, 80), steps_ref=640,
                                        convection=option)
        s3 = taylor_green_abc.spatial_convergence(3, (8, 16, 32), nu=0.05, t_end=0.25, cfl=0.25, convection=option)
    else:
        s2 = taylor_green_abc.spatial_convergence(2, (16, 32, 64, 128, 256), nu=0.01, t_end=1.0, cfl=0.25, convection=option)
        t2 = taylor_green_abc.temporal_convergence(2, 64, nu=0.1, t_end=1.0, steps=(40, 80, 160, 320), steps_ref=2560,
                                        convection=option)
        s3 = taylor_green_abc.spatial_convergence(3, (16, 32, 64), nu=0.05, t_end=0.5, cfl=0.25, convection=option)
    return {"spatial_2d": s2, "temporal_2d": t2, "spatial_3d": s3}


# ------------------------------------------------------------------------------------------- tangent and adjoint

def triad(option, rng: np.random.Generator, shape=(24, 20), h: float = 0.1) -> dict:
    """JVP against central differences (best of four step sizes) and the dot-product test of the VJP.

    The field is smooth plus noise of 1% so every branch of a nonlinear scheme is visited; ``v`` and ``w`` are
    standard normal.
    """
    import jax
    import jax.numpy as jnp

    from ...ref import ops

    conv = ops.convection(option)
    n = len(shape)
    idx = np.indices(shape) * h
    u = tuple(jnp.asarray(np.sin(idx[(d + 1) % n] + rng.uniform(0, TWO_PI)) + rng.uniform(-0.5, 0.5)
                          + 0.01 * rng.standard_normal(shape)) for d in range(n))
    v = tuple(jnp.asarray(rng.standard_normal(shape)) for _ in range(n))
    w = tuple(jnp.asarray(rng.standard_normal(shape)) for _ in range(n))
    f = lambda a: conv(a, h)  # noqa: E731
    _, jv = jax.jvp(f, (u,), (v,))
    scale = max(float(jnp.max(jnp.abs(a))) for a in jv)
    fd_errors = {}
    for eps in (1e-3, 1e-4, 1e-5, 1e-6):
        plus = f(tuple(a + eps * b for a, b in zip(u, v)))
        minus = f(tuple(a - eps * b for a, b in zip(u, v)))
        fd = tuple((p - m) / (2.0 * eps) for p, m in zip(plus, minus))
        fd_errors[f"{eps:g}"] = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(fd, jv)) / scale
    _, vjp = jax.vjp(f, u)
    (jtw,) = vjp(w)
    lhs = float(sum(jnp.sum(a * b) for a, b in zip(jv, w)))
    rhs = float(sum(jnp.sum(a * b) for a, b in zip(v, jtw)))
    return {"jvp_fd_rel": min(fd_errors.values()), "jvp_fd_by_eps": fd_errors,
            "dot_lhs": lhs, "dot_rhs": rhs, "dot_rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)}


# ------------------------------------------------------------------------------------------- determinism

def determinism(option, rng: np.random.Generator, n: int = 32, steps: int = 5, batch: int = 3) -> dict:
    """The jitted periodic step (2D, ``n`` cells, nu 1e-3, dt 0.05) with ``convection=option``: two runs from
    the same state compared bit for bit, and ``jax.vmap`` over ``batch`` states against single runs."""
    import jax
    import jax.numpy as jnp

    from ...ref import stepper
    from ...ref.grid import Grid

    grid = Grid.periodic_box(n, 2)
    states = [stepper.project(tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2)), grid.h)[0]
              for _ in range(batch)]
    step = stepper.make_step(grid.h, 1e-3, 0.05, convection=option)
    run = jax.jit(lambda u: stepper.advance(u, step, steps))
    first, second = run(states[0]), run(states[0])
    repeat = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(first, second))
    batched = jax.jit(jax.vmap(lambda u: stepper.advance(u, step, steps)))(
        jax.tree.map(lambda *xs: jnp.stack(xs), *states))
    diffs = []
    for k, s in enumerate(states):
        single = run(s)
        diffs.append(max(float(np.max(np.abs(np.asarray(b[k]) - np.asarray(a)))) for a, b in zip(single, batched)))
    scale = max(float(np.max(np.abs(np.asarray(a)))) for a in first)
    return {"repeat_bitwise": bool(repeat), "vmap_bitwise": bool(max(diffs) == 0.0),
            "vmap_max_abs": max(diffs), "vmap_rel": max(diffs) / scale, "steps": steps, "cells": n * n}


# ------------------------------------------------------------------------------------------- the device

def device_available() -> tuple[bool, str]:
    try:
        from ...cuda import step3d as c3
    except Exception as ex:  # pragma: no cover - import errors of the extension
        return False, f"fluidcraft.cuda.step3d: {ex}"
    if not c3.available():
        return False, c3.unavailable_reason()
    return True, ""


def device_rhs(option, box: str) -> dict:
    """The momentum right-hand side of the 3D core against the reference (``fluidcraft.harness.operators.device_check3d.check_rhs``)."""
    from . import device_check3d

    return device_check3d.check_rhs(box, option)


def device_lockstep(option, box: str, steps: int, seed: int | None = None) -> dict:
    """The 3D core against the reference step, step by step (fp64 V-cycles, CG tolerance 1e-10).

    ``seed`` None: ``fluidcraft.harness.operators.device_check3d.lockstep`` as it is (its fixed initial state); otherwise the same
    comparison from the inflow value plus a perturbation of 5% drawn with ``seed``, then the run repeated and
    compared bit for bit.
    """
    from . import device_check3d

    if seed is None:
        return device_check3d.lockstep(box, option, None, steps=steps)
    import jax.numpy as jnp

    from ...cuda import step3d as c3

    grid, bc = device_check3d.box_grid(box), device_check3d.box_bc(box)
    rng = np.random.default_rng(seed)
    u = [np.ones(grid.shape), np.zeros(grid.shape), np.zeros(grid.shape)]
    u = [a + 0.05 * rng.standard_normal(grid.shape) for a in u]
    u0 = device_check3d.bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u), None)
    ref = device_check3d.reference_run(grid, bc, steps, option, None, u0)
    core = c3.Flow3D(grid, device_check3d.NU, device_check3d.DT, bc, convection=option, mg_dtype=np.float64)
    core.set_state(tuple(np.asarray(a) for a in u0))
    live = device_check3d._live(grid)
    rows = []
    for k in range(steps):
        core.advance(1)
        du, phi = core.state()
        ru, rphi, rits = ref[k]
        scale = max(float(np.max(np.abs(a))) for a in ru)
        rel = max(float(np.max(np.abs(a - b))) for a, b in zip(du, ru)) / scale
        a, b = phi[live] - phi[live].mean(), rphi[live] - rphi[live].mean()
        prel = float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)
        hist = core.history(1)
        rows.append({"step": k + 1, "u_rel": rel, "phi_rel": prel,
                     "iters": [int(hist["iters1"][0]), int(hist["iters2"][0])], "ref_iters": rits})
    first = device_check3d.state_hash(*core.state())
    core.set_state(tuple(np.asarray(a) for a in u0))
    core.advance(steps)
    again = device_check3d.state_hash(*core.state())
    return {"box": box, "convection": option, "seed": int(seed), "steps": steps, "rows": rows,
            "u_rel_max": max(r["u_rel"] for r in rows), "phi_rel_max": max(r["phi_rel"] for r in rows),
            "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows), "repeat_bitwise": first == again}


def device_step_cost(option, cells=(64, 128, 128), steps: int = 50, launches: int = 3) -> dict:
    """Nanoseconds per cell-step of the 3D core on a periodic box (Taylor-Green start, fp64 V-cycles), the
    median of ``launches`` timed runs of ``steps`` steps after a warm-up of the same length."""
    from ...cuda import step3d as c3
    from ...ref.grid import Grid

    grid = Grid(shape=tuple(cells), h=TWO_PI / cells[2])
    x = [np.asarray(c) for c in grid.faces(0)], [np.asarray(c) for c in grid.faces(1)]
    u = (np.sin(x[0][2]) * np.cos(x[0][1]), -np.cos(x[1][2]) * np.sin(x[1][1]), np.zeros(grid.shape))
    core = c3.Flow3D(grid, 0.01, 0.2 * grid.h, (None, None, None), convection=option)
    core.set_state(u)
    core.advance(steps)
    times = []
    for _ in range(launches):
        core.set_state(u)
        t0 = time.perf_counter()
        core.advance(steps)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    return {"option": option, "cells": list(cells), "steps": steps, "seconds": times,
            "ns_per_cell_step": 1e9 * med / (int(np.prod(cells)) * steps)}


# ------------------------------------------------------------------------------------------- cost

def operator_cost(option, shape=(256, 256), calls: int = 20, launches: int = 3) -> dict:
    """Seconds per call of the jitted operator on a random field of ``shape`` (median of ``launches`` timings
    of ``calls`` calls each), on the default JAX backend."""
    import jax
    import jax.numpy as jnp

    from ...ref import ops

    conv = ops.convection(option)
    rng = np.random.default_rng(0)
    u = tuple(jnp.asarray(rng.standard_normal(shape)) for _ in shape)
    f = jax.jit(lambda a: conv(a, 0.1))
    jax.block_until_ready(f(u))
    times = []
    for _ in range(launches):
        t0 = time.perf_counter()
        for _ in range(calls):
            out = f(u)
        jax.block_until_ready(out)
        times.append((time.perf_counter() - t0) / calls)
    return {"option": option, "shape": list(shape), "backend": jax.default_backend(),
            "seconds_per_call": float(np.median(times)), "launches": times}
