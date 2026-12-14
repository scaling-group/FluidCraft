"""The self-propelled deforming-body step, split into timed parts and with opt-in fast options.

:func:`make_step` re-implements :func:`fluidcraft.ref.free_body._make_deforming_step`
(the :class:`~fluidcraft.ref.free_body.DeformingBody` path of
:func:`~fluidcraft.ref.free_body.make_coupled_step`) operation for operation, so
that with ``Options()`` it gives the original's bits; ``tests/suite/test_swimmer_step2d.py``
checks that. Its parts (``step.parts``) are the pieces the profiling bench
``S5`` times one by one: the body geometry, the momentum right-hand side,
the stage up to the batched Poisson solve, the solve, and the Schur update.

Options (:class:`Options`):

* ``solver="stack"``: the four solves of a stage (pressure and the three
  rigid-mode influence functions) in one CG on fields stacked on a trailing
  axis (:func:`fluidcraft.ref.poisson.solve_weighted_stack`), so the multigrid
  coefficients are read once for all four, where ``jax.vmap`` reads them
  once per solve. Same arithmetic per column.
* ``precision="float32"``: the V-cycle in single precision inside the
  double-precision CG (with ``flexible=True``, the Polak-Ribiere coefficient).
  Opt-in: results change at the solver tolerance.
* ``warm=True``: warm starts for the influence functions. The state gains an
  eighth entry, the influence solutions of the last step's two stages per
  unit stage coefficient; stage 1 starts from the second stage of the last
  step (nearly the same geometry), stage 2 from stage 1 plus the last step's
  change between its stages. Opt-in: results change at the solver tolerance.
* ``warm_pressure=True``: the pressure solves start from a linear
  extrapolation of the last two steps' stage-1 potentials (stage 1), and from
  the stage-1 potential plus the last step's change between its stages
  (stage 2), instead of the last potential and half the stage-1 potential.
  The state gains the same eighth entry. Opt-in.
* ``sweeps``: smoothing sweeps per V-cycle level (default 2, as the reference).
* ``tol``: the CG tolerance (default: the step's ``tol``). Opt-in.
* ``window=True``: everything about the body on its measurement window
  (:func:`fluidcraft.ref.swimmer2d.make_window_measure`, passed to
  :func:`make_step` as ``window_measure``): the weights, the weak-link
  pinning, the rigid modes, the momentum-free deformation and its divergence,
  the immersion of the predictor and of the rigid modes, the influence
  right-hand sides and the impulses. Only the Poisson weights, the source
  ``sigma`` and the compatibility weight are embedded in the whole grid. The
  values are those of the whole-grid computation (outside the window the
  body changes nothing), except that the sums over the body (mass matrix,
  impulses) run over the window, in another fixed order. Needs BDIM mixing,
  no walls and no closure. Opt-in.
* ``batched_layout`` (``solver="vmap"``): the layout of
  :func:`fluidcraft.ref.poisson.solve_weighted_batched` (default its own default,
  the stacked one; ``"vmap"`` the original ``jax.vmap`` layout).
* ``rolls`` (``solver="stack"``): the coarse stencils read their neighbours
  through rolls instead of padded copies (same values). Opt-in.
* ``lean_cg`` (``solver="stack"``): fewer passes over the CG vectors
  (:func:`fluidcraft.ref.poisson.solve_weighted_stack` with ``lean``). Opt-in.
* ``setup="window"`` (with ``window`` and ``solver="stack"``, periodic
  grids): the multigrid's Galerkin operators are formed only around the body
  (:func:`fluidcraft.ref.multigrid.galerkin_levels_window`); elsewhere they are
  the operators of unit weights, formed once. ``"window_apply"`` also
  applies those coarse operators as the uniform stencil outside the window
  (no coefficient reads there). Opt-in.
* ``sums="grouped"``: the fixed-order sums of the stacked CG and of the window
  path (impulses, mass matrix, compatibility, momentum) with the tree of
  ``ops.fixed_sum`` built several levels per expression
  (:func:`fluidcraft.ref.grouped_sum.fixed_sum`); a product fused into a sum may then
  differ in its last bits. Opt-in.
* ``tol_influence`` (``solver="stack"``): a separate, looser tolerance for
  the three influence columns. They enter the field only through the Schur
  correction ``dv`` (small once ``v*`` predicts the stage well), so their
  residual reaches the divergence scaled by ``|dv|``. Opt-in.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import ops
from .bdim import immersion, kern0, mix, with_body
from .bdim import divergence_source
from .free_body import momentum_free
from .boundary import convection_for
from .free_body import _WEAK, DeformingBody, _dot, _matvec, _pin_weak_cells, _Shape, rigid_modes
from .grid import Grid
from .multigrid import galerkin_levels_window, make_vcycle, make_vcycle_stack, uniform_levels
from .poisson import dead_cells, solve_weighted_batched, solve_weighted_stack
from .stepper import CORRECTORS, make_rhs
from . import grouped_sum
from .swimmer2d import embed, put, take

SOLVERS = ("vmap", "stack")


@dataclass(frozen=True)
class Options:
    """Fast options of :func:`make_step`; the defaults are the reference path."""

    solver: str = "vmap"
    precision: str | None = None
    flexible: bool = False
    warm: bool = False
    warm_pressure: bool = False
    sweeps: int = 2
    tol: float | None = None
    tol_influence: float | None = None
    window: bool = False
    sums: str = "fold"
    setup: str = "full"
    lean_cg: bool = False
    rolls: bool = False
    batched_layout: str | None = None

    def __post_init__(self) -> None:
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {self.solver!r}")
        if self.sums not in ("fold", "grouped"):
            raise ValueError(f"sums must be fold or grouped, got {self.sums!r}")
        if self.setup not in ("full", "window", "window_apply"):
            raise ValueError(f"setup must be full, window or window_apply, got {self.setup!r}")
        if self.setup != "full" and not (self.window and self.solver == "stack"):
            raise ValueError("setup='window' needs window=True and solver='stack'")
        if self.precision not in (None, "float64", "float32"):
            raise ValueError(f"precision must be None, float64 or float32, got {self.precision!r}")
        if self.solver == "vmap" and (self.precision == "float32" or self.flexible
                                      or self.tol_influence is not None or self.lean_cg):
            raise ValueError("precision, flexible and tol_influence need solver='stack'")

    def label(self) -> str:
        parts = [self.solver]
        if self.precision == "float32":
            parts.append("f32")
        if self.flexible:
            parts.append("pr")
        if self.warm:
            parts.append("warm")
        if self.warm_pressure:
            parts.append("wp")
        if self.sweeps != 2:
            parts.append(f"s{self.sweeps}")
        if self.fine != "xla":
            parts.append(self.fine)
        if self.tol is not None:
            parts.append(f"tol{self.tol:g}")
        if self.tol_influence is not None:
            parts.append(f"inf{self.tol_influence:g}")
        if self.window:
            parts.append("win")
        if self.sums != "fold":
            parts.append("grp")
        if self.lean_cg:
            parts.append("lcg")
        if self.rolls:
            parts.append("rol")
        if self.batched_layout == "vmap":
            parts.append("vml")
        if self.setup == "window":
            parts.append("hw")
        elif self.setup == "window_apply":
            parts.append("hwa")
        return "+".join(parts)


class Parts(NamedTuple):
    shape: object
    momentum: object
    prepare: object
    solve: object
    finish: object
    stage: object


def make_step(grid: Grid, nu: float, dt: float, body: DeformingBody, walls=None,
              eps_cells: float = 1.0, tol: float = 1e-10, maxiter: int = 500, immerse=mix,
              corrector: str = "once", closure=None, diagnostics: bool = False,
              options: Options | None = None, window_measure=None, convection=None):
    """Heun step for the field and one self-propelled deforming body (see the module docstring).

    Arguments as :func:`fluidcraft.ref.free_body.make_coupled_step` with ``mode="schur"``
    (``convection``: ``None`` is the default scheme).
    ``state = (u, phi, xc, q, q_prev, orientation, t)``, plus the warm-start
    entry with ``options.warm`` (:func:`initial_extra`). ``step.parts`` holds
    the timed parts.
    """
    opt = Options() if options is None else options
    if opt.window and (window_measure is None or walls is not None or immerse is not mix
                       or closure is not None):
        raise ValueError("window=True needs window_measure, BDIM mixing, no walls and no closure")
    if corrector not in CORRECTORS:
        raise ValueError(f"unknown corrector {corrector!r}")
    if grid.ndim != 2:
        raise NotImplementedError("deforming bodies are 2D only for now")
    h, n = grid.h, grid.ndim
    vol = h ** n
    eps = eps_cells * h
    link_sweeps = 4 * int(math.ceil(eps_cells)) + 2
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    dtype = faces[0][0].dtype
    period = tuple(length if p else None for length, p in zip(grid.lengths, grid.periodic))
    if walls is not None:
        centres = tuple(jnp.asarray(p) for p in grid.centres())
        wall_d, wall_n, wall_b = [], [], []
        for d in range(n):
            dist, normal = walls.sdf(faces[d])
            wall_d.append(jnp.asarray(dist))
            wall_n.append(tuple(jnp.asarray(c) for c in normal))
            wall_b.append(jnp.asarray(walls.velocity(faces[d])[d]))
        wall_dc = jnp.asarray(walls.sdf(centres)[0])
    s = float(body.density_ratio)
    force = jnp.asarray(body.force)
    rhs = make_rhs(h, nu, convection_for(grid, convection))
    solve_tol = tol if opt.tol is None else opt.tol
    stack = opt.solver == "stack"
    summer = grouped_sum.fixed_sum if opt.sums == "grouped" else ops.fixed_sum
    if opt.setup != "full" and not all(grid.periodic):
        raise ValueError("setup='window' needs a periodic grid")
    uniform = uniform_levels(grid.shape, h, dtype) if opt.setup != "full" else None
    work = None if opt.precision in (None, "float64") else jnp.float32

    def shape(xc, orientation, t):
        smp = body.measure(xc, orientation, t)
        if walls is None:
            dist, normal = tuple(smp.dist), tuple(smp.normal)
            own = tuple(jnp.ones(grid.shape, dtype) for _ in range(n))
            own_c = jnp.ones(grid.shape, dtype)
        else:
            dist, normal, own = [], [], []
            for d in range(n):
                o = smp.dist[d] < wall_d[d]
                dist.append(jnp.where(o, smp.dist[d], wall_d[d]))
                normal.append(tuple(jnp.where(o, a, b) for a, b in zip(smp.normal[d], wall_n[d])))
                own.append(o.astype(dtype))
            dist, normal, own = tuple(dist), tuple(normal), tuple(own)
            own_c = (smp.dist_c < wall_dc).astype(dtype)
        dist_c = smp.dist_c if walls is None else jnp.minimum(smp.dist_c, wall_dc)
        fluid_c = kern0(dist_c / eps)
        rigid = rigid_modes(faces, xc, period)
        modes = [tuple(o * c for o, c in zip(own, m)) for m in rigid]
        mu0 = tuple(kern0(dd / eps) for dd in dist)
        if body.weak_link > 0.0:
            mu0 = _pin_weak_cells(mu0, fluid_c, body.weak_link, link_sweeps)
        weight = tuple(1.0 - m for m in mu0)
        udef = tuple(o * v for o, v in zip(own, smp.velocity))
        free, c, mass = momentum_free(udef, modes, weight, vol)
        if body.sigma:
            sigma = own_c * divergence_source(udef, smp.dist_c, eps, h)
        else:
            sigma = jnp.zeros(grid.shape, dtype)
        return _Shape(dist, normal, mu0, fluid_c, own, own_c, rigid, modes, free,
                      sigma, c, mass, smp.extent)

    def immersed(shp, q):
        bvel = []
        for d in range(n):
            b = sum(q[k] * shp.modes[k][d] for k in range(len(shp.modes))) + shp.udef[d]
            if walls is not None:
                b = shp.own[d] * b + (1.0 - shp.own[d]) * wall_b[d]
            bvel.append(b)
        imm = immersion(shp.dist, shp.normal, tuple(bvel), eps, shp.sigma)
        if body.weak_link > 0.0:
            mu1n = tuple(tuple(jnp.where(m == 0.0, 0.0, c) for c in row)
                         for m, row in zip(shp.mu0, imm.mu1n))
            imm = dataclasses.replace(imm, mu0=shp.mu0, mu1n=mu1n)
        return imm

    def impulse(imm, shp, mixed, f, phi):
        mix_part = jnp.stack([_dot(e, tuple(a - b for a, b in zip(mixed, f)), vol) for e in shp.modes])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(shp.own_c * phi
                                * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h))
            for e in shp.rigid])
        return mix_part + pres_part

    def prepare(f_in, base, coef, shp, v_star):
        """Everything of a stage before the Poisson solve: ``(imm, mixed, ws, live, rhs0, imbalance, rhs_all)``."""
        imm = immersed(shp, v_star)
        g = immerse(f_in, imm, h)
        mixed = g if base is None else tuple(a + coef * b for a, b in zip(base, g))
        zero = tuple(jnp.zeros_like(c) for c in f_in)
        ws = [tuple(coef * c for c in immerse(zero, with_body(imm, e), h)) for e in shp.modes]
        live = jnp.logical_not(dead_cells(imm.mu0))
        rhs0 = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
        fluid = jnp.where(live, shp.fluid_c, 0.0)
        imbalance = ops.fixed_sum(rhs0)
        rhs0 = jnp.where(live, rhs0 - (imbalance / ops.fixed_sum(fluid)) * fluid, 0.0)
        cols = [rhs0] + [jnp.where(live, ops.divergence(w, h), 0.0) for w in ws]
        rhs_all = jnp.stack(cols, axis=-1) if stack else jnp.stack(cols)
        return imm, mixed, ws, live, rhs0, imbalance, rhs_all

    def solve(rhs_all, mu0, x0, start=None):
        """The batched CG of a stage in the solver's layout: ``(phis, iterations, residuals)``."""
        if stack:
            coefs = windows = None
            if opt.setup != "full":
                coefs, windows = galerkin_levels_window(mu0, h, start, wshape, uniform,
                                                        with_windows=True)
                if opt.setup != "window_apply":
                    windows = None
            pre = make_vcycle_stack(mu0, h, sweeps=opt.sweeps, periodic=grid.periodic, dtype=work,
                                    coefs=coefs, windows=windows,
                                    uniform=uniform, rolls=opt.rolls)
            tols = solve_tol
            if opt.tol_influence is not None:
                tols = jnp.asarray([solve_tol] + [opt.tol_influence] * (rhs_all.shape[-1] - 1),
                                   dtype=rhs_all.dtype)
            return solve_weighted_stack(rhs_all, mu0, h, x0=x0, tol=tols, maxiter=maxiter,
                                        precond=pre, periodic=grid.periodic, flexible=opt.flexible,
                                        summer=None if opt.sums == "fold" else summer,
                                        lean=opt.lean_cg)
        if opt.sweeps != 2:
            pre = make_vcycle(mu0, h, sweeps=opt.sweeps, periodic=grid.periodic)
        else:
            pre = "mg"
        return solve_weighted_batched(rhs_all, mu0, h, x0=x0, tol=solve_tol, maxiter=maxiter,
                                      precond=pre, layout=opt.batched_layout)

    def column(phis, k):
        return phis[..., k] if stack else phis[k]

    def x0_of(phi0, inf0):
        if inf0 is None:
            zeros = [jnp.zeros_like(phi0) for _ in range(3)]
            return jnp.stack([phi0] + zeros, axis=-1) if stack else jnp.stack([phi0] + zeros)
        if stack:
            return jnp.concatenate([phi0[..., None], inf0], axis=-1)
        return jnp.concatenate([phi0[None], inf0], axis=0)

    def finish(imm, shp, mixed, ws, phis, iters, res, f_ref, coef, q_base, v_star, q_n, mass_n,
               q_half, live, rhs0, imbalance):
        """The Schur update of a stage after the solve: ``(u, phi, v, impulse, stats)``."""
        phi = column(phis, 0)
        u = tuple(a - m * b for a, m, b in zip(mixed, imm.mu0, ops.gradient(phi, h)))
        imp = impulse(imm, shp, mixed, f_ref, phi)
        responses = [(w, column(phis, 1 + k)) for k, w in enumerate(ws)]
        d_imp = jnp.stack([
            impulse(imm, shp, tuple(a + b for a, b in zip(f_ref, w)), f_ref, phi_k)
            for w, phi_k in responses], axis=1)
        q_end = q_base + coef * v_star
        residual = ((s - 1.0) * (_matvec(shp.mass, q_end) - _matvec(mass_n, q_n)) / dt
                    + (q_half + imp) / dt - force)
        jac = coef * (s - 1.0) * shp.mass / dt + d_imp / dt
        dv = jnp.linalg.solve(jac, -residual)
        grads = [ops.gradient(pk, h) for _, pk in responses]
        u = tuple(ud + sum(dv[k] * (w[d] - imm.mu0[d] * gk[d])
                           for k, ((w, _), gk) in enumerate(zip(responses, grads)))
                  for d, ud in enumerate(u))
        phi = phi + sum(dv[k] * pk for k, (_, pk) in enumerate(responses))
        strength = None
        for d in range(n):
            m = jnp.maximum(imm.mu0[d], jnp.roll(imm.mu0[d], -1, axis=d))
            strength = m if strength is None else jnp.maximum(strength, m)
        weakest = jnp.min(jnp.where(live, strength, jnp.inf))
        weak_rhs = jnp.max(jnp.where(live & (strength < _WEAK), jnp.abs(rhs0), 0.0))
        return (u, phi, v_star + dv, imp + _matvec(d_imp, dv),
                (iters, res, imbalance * vol, weakest, weak_rhs))

    # ------------------------------------------------------------------ the window path
    wshape = None if window_measure is None else tuple(window_measure.window)

    def shape_w(xc, orientation, t):
        smp = window_measure(xc, orientation, t)
        start = smp.start
        fluid_c = kern0(smp.dist_c / eps)
        # the lever arms from the stored face coordinates (wrapped), as on the whole grid
        win_faces = [tuple(take(c, start, wshape) for c in faces[d]) for d in range(n)]
        rigid = rigid_modes(win_faces, xc, period)
        modes = [tuple(c for c in m) for m in rigid]
        mu0 = tuple(kern0(dd / eps) for dd in smp.dist)
        if body.weak_link > 0.0:
            mu0 = _pin_weak_cells(mu0, fluid_c, body.weak_link, link_sweeps)
        weight = tuple(1.0 - m for m in mu0)
        udef = tuple(smp.velocity)
        free, c, mass = grouped_sum.momentum_free(udef, modes, weight, vol, summer)
        if body.sigma:
            sigma = divergence_source(udef, smp.dist_c, eps, h)
        else:
            sigma = jnp.zeros(wshape, dtype)
        full = {"mu0": tuple(embed(grid.shape, m, start, 1.0) for m in mu0),
                "sigma": embed(grid.shape, sigma, start, 0.0),
                "fluid": embed(grid.shape, fluid_c, start, 1.0), "start": start}
        return _Shape(tuple(smp.dist), tuple(smp.normal), mu0, fluid_c, None, None, rigid, modes, free,
                      sigma, c, mass, smp.extent), full

    def immersed_w(shp, q):
        bvel = tuple(sum(q[k] * shp.modes[k][d] for k in range(len(shp.modes))) + shp.udef[d]
                     for d in range(n))
        imm = immersion(shp.dist, shp.normal, bvel, eps, shp.sigma)
        if body.weak_link > 0.0:
            mu1n = tuple(tuple(jnp.where(m == 0.0, 0.0, c) for c in row)
                         for m, row in zip(shp.mu0, imm.mu1n))
            imm = dataclasses.replace(imm, mu0=shp.mu0, mu1n=mu1n)
        return imm

    def impulse_w(imm, shp, mixed_w, f_w, phi_w):
        mix_part = jnp.stack([grouped_sum.dot(e, tuple(a - b for a, b in zip(mixed_w, f_w)), vol, summer)
                              for e in shp.modes])
        pres_part = jnp.stack([
            vol * summer(phi_w * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h))
            for e in shp.rigid])
        return mix_part + pres_part

    def prepare_w(f_in, base, coef, shpf, v_star):
        shp, full = shpf
        start = full["start"]
        imm = immersed_w(shp, v_star)
        f_w = tuple(take(c, start, wshape) for c in f_in)
        g_w = immerse(f_w, imm, h)
        g = tuple(put(c, gw, start) for c, gw in zip(f_in, g_w))
        mixed = g if base is None else tuple(a + coef * b for a, b in zip(base, g))
        zero = tuple(jnp.zeros_like(c) for c in f_w)
        ws = [tuple(coef * c for c in immerse(zero, with_body(imm, e), h)) for e in shp.modes]
        live = jnp.logical_not(dead_cells(full["mu0"]))
        rhs0 = jnp.where(live, ops.divergence(mixed, h) - full["sigma"], 0.0)
        fluid = jnp.where(live, full["fluid"], 0.0)
        imbalance = summer(rhs0)
        rhs0 = jnp.where(live, rhs0 - (imbalance / summer(fluid)) * fluid, 0.0)
        cols = [rhs0] + [jnp.where(live, embed(grid.shape, ops.divergence(w, h), start, 0.0), 0.0)
                         for w in ws]
        rhs_all = jnp.stack(cols, axis=-1) if stack else jnp.stack(cols)
        return imm, mixed, ws, live, rhs0, imbalance, rhs_all

    def finish_w(imm, shpf, mixed, ws, phis, iters, res, f_ref, coef, q_base, v_star, q_n, mass_n,
                 q_half, live, rhs0, imbalance):
        shp, full = shpf
        start = full["start"]
        mu_full = full["mu0"]

        def win(a):
            return take(a, start, wshape)

        phi = column(phis, 0)
        u = tuple(a - m * b for a, m, b in zip(mixed, mu_full, ops.gradient(phi, h)))
        mixed_w = tuple(win(c) for c in mixed)
        fref_w = tuple(win(c) for c in f_ref)
        imp = impulse_w(imm, shp, mixed_w, fref_w, win(phi))
        responses = [(w, column(phis, 1 + k)) for k, w in enumerate(ws)]
        d_imp = jnp.stack([
            impulse_w(imm, shp, tuple(a + b for a, b in zip(fref_w, w)), fref_w, win(phi_k))
            for w, phi_k in responses], axis=1)
        q_end = q_base + coef * v_star
        residual = ((s - 1.0) * (_matvec(shp.mass, q_end) - _matvec(mass_n, q_n)) / dt
                    + (q_half + imp) / dt - force)
        jac = coef * (s - 1.0) * shp.mass / dt + d_imp / dt
        dv = jnp.linalg.solve(jac, -residual)
        grads = [ops.gradient(pk, h) for _, pk in responses]
        wide = [tuple(embed(grid.shape, c, start, 0.0) for c in w) for w, _ in responses]
        u = tuple(ud + sum(dv[k] * (wide[k][d] - mu_full[d] * gk[d]) for k, gk in enumerate(grads))
                  for d, ud in enumerate(u))
        phi = phi + sum(dv[k] * pk for k, (_, pk) in enumerate(responses))
        strength = None
        for d in range(n):
            m = jnp.maximum(imm.mu0[d], jnp.roll(imm.mu0[d], -1, axis=d))
            strength = m if strength is None else jnp.maximum(strength, m)
        live_w = jnp.logical_not(dead_cells(imm.mu0))
        weakest = jnp.minimum(jnp.min(jnp.where(live_w, strength, jnp.inf)), 1.0)
        weak_rhs = jnp.max(jnp.where(live_w & (strength < _WEAK), jnp.abs(win(rhs0)), 0.0))
        return (u, phi, v_star + dv, imp + _matvec(d_imp, dv),
                (iters, res, imbalance * vol, weakest, weak_rhs))

    if opt.window:
        shape, prepare, finish = shape_w, prepare_w, finish_w

        def solve_weights(imm, shp):
            return shp[1]["mu0"]

        def shape_of(shp):
            return shp[0]

        def window_start(shp):
            return shp[1]["start"]
    else:
        def solve_weights(imm, shp):
            return imm.mu0

        def shape_of(shp):
            return shp

        def window_start(shp):
            return None

    def stage(f_in, f_ref, base, coef, q_base, shp, v_star, q_n, mass_n, q_half, phi0, inf0=None):
        """One coupled stage; returns ``(u, phi, v, impulse, stats, influence per unit coef)``."""
        imm, mixed, ws, live, rhs0, imbalance, rhs_all = prepare(f_in, base, coef, shp, v_star)
        phis, iters, res = solve(rhs_all, solve_weights(imm, shp), x0_of(phi0, inf0), window_start(shp))
        out = finish(imm, shp, mixed, ws, phis, iters, res, f_ref, coef, q_base, v_star, q_n,
                     mass_n, q_half, live, rhs0, imbalance)
        inf = (phis[..., 1:] if stack else phis[1:]) / coef
        return out + (inf,)

    def momentum(u, shp, q):
        if closure is None:
            return rhs(u)
        return rhs(closure(u, immersed(shp, q), h))

    keeps = opt.warm or opt.warm_pressure

    def step(state):
        u, phi, xc, q, _, orientation, t = state[:7]
        extra = state[7] if keeps else None
        prev = extra if opt.warm else None
        zq = jnp.zeros_like(q)
        shp0 = shape(xc, orientation, t)
        f1 = tuple(a + dt * b for a, b in zip(u, momentum(u, shp0, q)))
        inf1_0 = None if prev is None else 1.0 * prev[1]
        x0_p1 = phi
        if opt.warm_pressure:
            p1_prev, p1_prev2, count = extra[2], extra[3], extra[4]
            x0_p1 = jnp.where(count >= 2, 2.0 * p1_prev - p1_prev2, phi)
        u1, phi1, q1, imp1, st1, inf1 = stage(f1, f1, None, 1.0, zq, shp0, q, q,
                                              shape_of(shp0).mass, zq, x0_p1, inf1_0)
        frame0 = q - shape_of(shp0).correction
        xc1 = tuple(c + dt * frame0[k] for k, c in enumerate(xc))
        orientation1 = body.advance(orientation, frame0[n:], dt)
        t1 = t + dt
        shp1 = shape(xc1, orientation1, t1)
        r1 = momentum(u1, shp1, q1)
        w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
        if corrector == "remix":
            f_in, base, coef, q_base, v2_star = w, None, 1.0, zq, q1
        else:
            f_in = tuple(a + dt * c for a, c in zip(u, r1))
            base, coef, q_base = tuple(0.5 * a for a in u1), 0.5, 0.5 * q1
            v2_star = 2.0 * q1 - q
        inf2_0 = None if prev is None else coef * (inf1 + (prev[1] - prev[0]))
        x0_p2 = 0.5 * phi1
        if opt.warm_pressure:
            x0_p2 = jnp.where(count >= 1, 0.5 * phi1 + 0.5 * (phi - p1_prev), 0.5 * phi1)
        u2, phi2, v2, imp2, st2, inf2 = stage(f_in, w, base, coef, q_base, shp1, v2_star, q,
                                              shape_of(shp0).mass, 0.5 * imp1, x0_p2, inf2_0)
        q2 = q_base + coef * v2
        frame = 0.5 * (frame0 + q2 - shape_of(shp1).correction)
        xc_next = tuple(c + dt * frame[k] for k, c in enumerate(xc))
        orientation_next = body.advance(orientation, frame[n:], dt)
        new = (u2, 2.0 * phi2, xc_next, q2, q, orientation_next, t1)
        if keeps:
            if opt.warm_pressure:
                new = new + ((inf1, inf2, phi1, p1_prev, count + 1),)
            else:
                new = new + ((inf1, inf2),)
        if not diagnostics:
            return new
        info = {"cg_iterations": jnp.stack([st1[0], st2[0]]),
                "cg_residual": jnp.stack([st1[1], st2[1]]),
                "net_source": jnp.stack([st1[2], st2[2]]),
                "weakest_cell": jnp.stack([st1[3], st2[3]]),
                "weak_rhs": jnp.stack([st1[4], st2[4]]),
                "correction": jnp.stack([shape_of(shp0).correction, shape_of(shp1).correction]),
                "frame_velocity": frame,
                "extent": jnp.maximum(shape_of(shp0).extent, shape_of(shp1).extent),
                "momentum": jnp.stack([vol * summer(c) for c in u2])}
        return new, info

    step.parts = Parts(shape, momentum, prepare, solve, finish, stage)
    step.options = opt
    step.initial_extra = lambda: initial_extra(grid, opt)
    return step


def initial_extra(grid: Grid, options: Options):
    """The warm-start entry of the state before the first step (no previous solutions)."""
    if options.solver == "stack":
        z = jnp.zeros(tuple(grid.shape) + (3,))
    else:
        z = jnp.zeros((3,) + tuple(grid.shape))
    if options.warm_pressure:
        p = jnp.zeros(tuple(grid.shape))
        return (z, z, p, p, jnp.asarray(0, dtype=jnp.int32))
    return (z, z)
