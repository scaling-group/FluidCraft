"""Lagrangian-marker immersed boundary (IBPM) for thin structures, reference layer.

* Roma, Peskin & Berger (1999) 3-point kernel on the MAC faces; ``E`` interpolates the face velocities to the
  markers, ``E^T`` (its exact transpose, by ``jax.linear_transpose``) spreads marker values onto the faces.
* :func:`make_ib_step`: the bounded Heun step of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`
  (same operators, same order) with a marker constraint in each stage: ``u_k = P(field_k) + P0 E^T F_k`` and
  ``E u_k = V`` (markers at ``t_{n+1}``), solved for ``F_k`` with ``B = E P0 E^T`` by CG on the marker vector.
  ``P0`` is the homogeneous weighted projection. Without markers the step is the bounded step, operation for
  operation (test in ``tests/suite/test_ib.py``).

``F`` has the units of a face velocity increment (as the localized BDIM impulse): marker ``j`` gives the fluid
the force ``rho_f h^n F_j / dt`` in a stage of weight one; the step's impulse on the faces is
``E^T F_1 / 2 + E^T F_2`` (stage weights 1/2 and 1, as :func:`fluidcraft.ref.structures.thin_body.body_impulse`).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .. import ops
from ..boundary import OUTFLOW_MODES, PRESCRIBED_MODES, _check, _momentum_parts, poisson_weights
from ..grid import Grid
from ..poisson import dead_cells, make_preconditioner, solve_weighted
from ..stepper import CORRECTORS, corrector_input
from ..bdim import mix


# --------------------------------------------------------------------------- kernel and transfer

def roma(r):
    """Roma, Peskin & Berger (1999) 3-point kernel, ``r`` in cells; support ``|r| <= 3/2``, sums to 1."""
    a = jnp.abs(r)
    inner = (1.0 + jnp.sqrt(jnp.maximum(1.0 - 3.0 * a * a, 0.0))) / 3.0
    outer = (5.0 - 3.0 * a - jnp.sqrt(jnp.maximum(1.0 - 3.0 * (1.0 - a) ** 2, 0.0))) / 6.0
    return jnp.where(a <= 0.5, inner, jnp.where(a <= 1.5, outer, 0.0))


@dataclass(frozen=True)
class Transfer:
    """``E`` and ``E^T`` for markers ``X`` (M, n) on ``grid``: ``interp(u) -> (M, n)``, ``spread(F) -> faces``."""

    grid: Grid
    X: jax.Array

    def _stencil(self, d: int):
        """Stored indices (M, 3**n, n) and weights (M, 3**n) of the faces of component ``d`` around each marker."""
        g = self.grid
        n = g.ndim
        idx, wts = [], []
        for e in range(n):
            off = 0.0 if e == d else 0.5
            s = self.X[:, e] / g.h - off + g.ghost[e]          # continuous stored index
            c = jnp.round(s)
            k = jnp.arange(-1, 2)
            i = (c[:, None] + k[None, :]).astype(jnp.int32)    # (M, 3)
            idx.append(i)
            wts.append(roma(s[:, None] - i))
        if n == 2:
            I = jnp.stack(jnp.broadcast_arrays(idx[0][:, :, None], idx[1][:, None, :]), -1).reshape(-1, 9, 2)
            W = (wts[0][:, :, None] * wts[1][:, None, :]).reshape(-1, 9)
        else:
            I = jnp.stack(jnp.broadcast_arrays(idx[0][:, :, None, None], idx[1][:, None, :, None],
                                               idx[2][:, None, None, :]), -1).reshape(-1, 27, 3)
            W = (wts[0][:, :, None, None] * wts[1][:, None, :, None] * wts[2][:, None, None, :]).reshape(-1, 27)
        return I, W

    def interp(self, u):
        out = []
        for d in range(self.grid.ndim):
            I, W = self._stencil(d)
            vals = u[d][tuple(I[..., e] for e in range(self.grid.ndim))]
            out.append(jnp.sum(W * vals, axis=1))
        return jnp.stack(out, axis=1)

    def spread(self, F):
        zero = tuple(jnp.zeros(self.grid.shape, dtype=F.dtype) for _ in range(self.grid.ndim))
        (out,) = jax.linear_transpose(self.interp, zero)(F)
        return out


# --------------------------------------------------------------------------- Krylov on the marker vector

def cg_markers(apply, b, x0, tol: float, maxiter: int):
    """Plain CG for a symmetric positive (semi)definite ``apply`` on marker arrays; returns ``(x, iterations)``.

    Stops when ``|r| <= tol |b|`` (or ``b = 0``)."""
    bn = jnp.sqrt(jnp.sum(b * b))
    r0 = b - apply(x0)

    def cond(c):
        x, r, p, rr, k = c
        return (jnp.sqrt(rr) > tol * bn) & (k < maxiter)

    def body(c):
        x, r, p, rr, k = c
        ap = apply(p)
        alpha = rr / jnp.sum(p * ap)
        x = x + alpha * p
        r = r - alpha * ap
        rr_new = jnp.sum(r * r)
        p = r + (rr_new / rr) * p
        return x, r, p, rr_new, k + 1

    x, r, p, rr, k = jax.lax.while_loop(cond, body, (x0, r0, r0, jnp.sum(r0 * r0), jnp.asarray(0)))
    return x, k


def pcg_markers(apply, b, x0, minv, tol: float, maxiter: int, flexible: bool = True):
    """Preconditioned CG on marker arrays (K-IB diagnosis): ``apply(F) -> (B F, inner)``
    returns the inner (Poisson CG) iterations it took; ``minv(r)`` applies the preconditioner. ``flexible``
    takes the Polak-Ribiere coefficient, for inner solves that are not exact. Returns ``(x, iterations,
    inner_iterations)``; stops when ``|r| <= tol |b|``."""
    bn = jnp.sqrt(jnp.sum(b * b))
    a0, i0 = apply(x0)
    r0 = b - a0
    z0 = minv(r0)

    def cond(c):
        x, r, z, p, rz, k, inner = c
        return (jnp.sqrt(jnp.sum(r * r)) > tol * bn) & (k < maxiter)

    def body(c):
        x, r, z, p, rz, k, inner = c
        ap, it = apply(p)
        alpha = rz / jnp.sum(p * ap)
        x = x + alpha * p
        r_new = r - alpha * ap
        z_new = minv(r_new)
        rz_new = jnp.sum(r_new * z_new)
        num = jnp.sum(z_new * (r_new - r)) if flexible else rz_new
        p = z_new + (num / rz) * p
        return x, r_new, z_new, p, rz_new, k + 1, inner + it

    x, r, z, p, rz, k, inner = jax.lax.while_loop(
        cond, body, (x0, r0, z0, z0, jnp.sum(r0 * z0), jnp.asarray(0), jnp.asarray(i0)))
    return x, k, inner


# --------------------------------------------------------------------------- the step

@dataclass(frozen=True)
class MarkerSet:
    """Markers at ``t_{n+1}``: positions ``X`` (M, n), velocities of stage 1 and 2 ``V1``, ``V2`` (M, n), and
    ``active`` (M,) (markers in the constraint; the others are held by a BDIM body). ``F0`` (M, n): first guess."""

    X: jax.Array
    V1: jax.Array
    V2: jax.Array
    active: jax.Array
    F0: jax.Array


jax.tree_util.register_pytree_node(
    MarkerSet, lambda m: ((m.X, m.V1, m.V2, m.active, m.F0), None), lambda _, c: MarkerSet(*c))


def make_ib_step(grid: Grid, nu: float, dt: float, bc, convection=None, tol: float = 1e-10, maxiter: int = 500,
                 corrector: str = "once", immerse=mix, closure=None, inflow_factor=None, outflow: str = "all",
                 prescribed: str = "mixed", compatible: bool = False, ib_tol: float = 1e-10,
                 ib_maxiter: int = 200, marker_precond=None, inner_tol: float | None = None,
                 count_inner: bool = False, solver: str = "nested", block_m: int = 10, block_vcycles: int = 1,
                 block_cycles: int = 20):
    """The bounded immersed Heun step with a marker constraint in each stage (I2: prescribed motion).

    K-IB diagnosis options (default off, the arithmetic above unchanged): ``marker_precond(X, active, extra)``
    returns a preconditioner ``r -> z`` for the marker Krylov (e.g. :mod:`fluidcraft.ref.markers.lattice_green`); ``inner_tol``
    the tolerance of the Poisson solves inside it (default ``tol``; inexact solves use the flexible CG);
    ``count_inner`` records the inner Poisson iterations (``ib_inner``). ``solver="block"`` (K-IB primary,
    :mod:`fluidcraft.ref.markers.block_fgmres`) solves each stage's (phi, F) by one FGMRES(``block_m``) with ``block_vcycles``
    V-cycles per pressure-block application and ``marker_precond`` (required) for the marker block; the stage's
    potential is then the whole one (projection and markers), and ``ib_iterations`` holds [FGMRES iterations,
    V-cycles] per stage.

    ``step(u, phi, imm, markers=None, precond="mg", t=0.0)`` (``t`` only with ``inflow_factor``) returns
    ``(u_next, phi_next, stages)``; ``stages`` has the keys of the bounded step plus ``F1``, ``F2`` (marker
    unknowns), ``phiF1``, ``phiF2`` (the potentials of ``P0 E^T F``) and ``ib_iterations`` (CG on the
    markers). With ``markers=None`` the step is the bounded step."""
    if corrector not in CORRECTORS or outflow not in OUTFLOW_MODES or prescribed not in PRESCRIBED_MODES:
        raise ValueError("unknown corrector, outflow or prescribed mode")
    bc = _check(grid, bc)
    h = grid.h
    fill, correct, rhs = _momentum_parts(grid, nu, bc, convection, closure)

    def immersed(f, imm, h_, factor=None):
        out = immerse(fill(f, factor), imm, h_)
        return out if prescribed == "mixed" else fill(out, factor)

    def project(field, imm, mu, live, phi0, precond):
        if outflow == "all":
            mixed = correct(field)
        elif outflow == "live":
            mixed = correct(field, live)
        elif outflow == "balance":
            mixed = correct(field, live, imm.mu0, balance=imm.sigma)
        else:
            mixed = correct(field, live, imm.mu0)
        div = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
        phi, iters, _ = solve_weighted(div, mu, h, x0=phi0, tol=tol, maxiter=maxiter,
                                       precond=precond, periodic=grid.periodic, compatible=compatible)
        g = ops.gradient(phi, h)
        return mixed, tuple(a - m * b for a, m, b in zip(mixed, mu, g)), phi, iters

    def p0(e, mu, live, precond, tol_=None, with_iters=False):
        """The homogeneous weighted projection of a face field (no inflow, no divergence target)."""
        div = jnp.where(live, ops.divergence(e, h), 0.0)
        phi, iters, _ = solve_weighted(div, mu, h, tol=tol if tol_ is None else tol_, maxiter=maxiter,
                                       precond=precond, periodic=grid.periodic, compatible=True)
        g = ops.gradient(phi, h)
        out = tuple(a - m * b for a, m, b in zip(e, mu, g))
        return (out, phi, iters) if with_iters else (out, phi)

    blockish = solver in ("block", "block3")   # block3: as block here; make_ib_fsi adds the structure block
    special = marker_precond is not None or inner_tol is not None or count_inner or blockish
    t_in = tol if inner_tol is None else inner_tol
    if solver not in ("nested", "block", "block3"):
        raise ValueError(f"unknown solver {solver!r}")
    if blockish and marker_precond is None:
        raise ValueError("solver='block' needs marker_precond (the marker block's preconditioner)")

    def corrected(field, imm, live):
        """The field the projection takes (the outflow correction of ``project``), without the solve."""
        if outflow == "all":
            return correct(field)
        if outflow == "live":
            return correct(field, live)
        if outflow == "balance":
            return correct(field, live, imm.mu0, balance=imm.sigma)
        return correct(field, live, imm.mu0)

    def block_stage(field, imm, mu, live, approx, markers, V, phi0, C=None, minv=None):
        from . import block_fgmres
        mixed = corrected(field, imm, live)
        if minv is None:
            minv = marker_precond(markers.X, markers.active, C)
        u_k, phi_k, F, its, vc, rt = block_fgmres.solve_stage(grid, mu, live, approx, markers.X, markers.active, mixed,
                                                      imm.sigma, V, C, minv, phi0, markers.F0, ib_tol, block_m,
                                                      block_cycles, block_vcycles)
        return mixed, u_k, phi_k, F, jnp.stack([its, vc, rt])

    def constrain(u_k, mu, live, precond, markers, V):
        tr = Transfer(grid, markers.X)
        act = markers.active[:, None]

        def apply(F):
            F = jnp.where(act, F, 0.0)
            pe, _ = p0(tr.spread(F), mu, live, precond)
            return jnp.where(act, tr.interp(pe), 0.0)

        b = jnp.where(act, V - tr.interp(u_k), 0.0)
        if not special:
            F, k = cg_markers(apply, b, jnp.where(act, markers.F0, 0.0), ib_tol, ib_maxiter)
            pe, phiF = p0(tr.spread(F), mu, live, precond)
            return tuple(a + c for a, c in zip(u_k, pe)), F, phiF, k

        def apply_c(F):
            F = jnp.where(act, F, 0.0)
            pe, _, it = p0(tr.spread(F), mu, live, precond, t_in, True)
            return jnp.where(act, tr.interp(pe), 0.0), it

        minv = (lambda r: r) if marker_precond is None else marker_precond(markers.X, markers.active, None)
        F, k, inner = pcg_markers(apply_c, b, jnp.where(act, markers.F0, 0.0), minv, ib_tol, ib_maxiter,
                                  flexible=inner_tol is not None)
        pe, phiF, it = p0(tr.spread(F), mu, live, precond, t_in, True)
        return tuple(a + c for a, c in zip(u_k, pe)), F, phiF, jnp.stack([k, inner + it])

    def advance(u, phi, imm, markers, precond, now, new):
        mu = poisson_weights(imm, grid)
        live = jnp.logical_not(dead_cells(mu))
        approx = make_preconditioner(mu, h, precond, grid.periodic)
        r0 = rhs(u, imm, now)
        f1 = tuple(a + dt * b for a, b in zip(u, r0))
        extra = {}
        if markers is not None and blockish:
            mixed1, u1, phi1, F1, k1 = block_stage(immersed(f1, imm, h, new), imm, mu, live, approx, markers,
                                                   markers.V1, phi)
            it1, phiF1 = jnp.asarray(0), jnp.zeros_like(phi1)
            markers = MarkerSet(markers.X, markers.V1, markers.V2, markers.active, F1)
        else:
            mixed1, u1, phi1, it1 = project(immersed(f1, imm, h, new), imm, mu, live, phi, approx)
        if markers is not None and not blockish:
            u1, F1, phiF1, k1 = constrain(u1, mu, live, approx, markers, markers.V1)
            markers = MarkerSet(markers.X, markers.V1, markers.V2, markers.active, F1)
        r1 = rhs(u1, imm, new)
        field, w = corrector_input(u, u1, r1, dt, imm, h,
                                   lambda f, imm_, h_: immersed(f, imm_, h_, new), corrector)
        if markers is not None and blockish:
            mixed2, u2, phi2, F2, k2 = block_stage(field, imm, mu, live, approx, markers, markers.V2, 0.5 * phi1)
            it2, phiF2 = jnp.asarray(0), jnp.zeros_like(phi2)
        else:
            mixed2, u2, phi2, it2 = project(field, imm, mu, live, 0.5 * phi1, approx)
        if markers is not None and not blockish:
            u2, F2, phiF2, k2 = constrain(u2, mu, live, approx, markers, markers.V2)
        if markers is not None:
            extra = {"F1": F1, "F2": F2, "phiF1": phiF1, "phiF2": phiF2, "ib_iterations": jnp.stack([k1, k2])}
        out = {"f1": f1, "mixed1": mixed1, "u1": u1, "phi1": phi1,
               "w": w, "mixed2": mixed2, "u2": u2, "phi2": phi2,
               "iterations": jnp.stack([it1, it2]), **extra}
        return fill(u2, new), 2.0 * phi2, out

    if inflow_factor is None:
        def step(u, phi, imm, markers=None, precond="mg"):
            return advance(u, phi, imm, markers, precond, None, None)
    else:
        def step(u, phi, imm, markers=None, precond="mg", t=0.0):
            return advance(u, phi, imm, markers, precond, inflow_factor(t), inflow_factor(t + dt))

    # the pieces, for the strongly coupled step (make_ib_fsi); attaching them changes nothing above
    step.parts = {"fill": fill, "rhs": rhs, "immersed": immersed, "project": project, "p0": p0,
                  "constrain": constrain, "inflow_factor": inflow_factor, "corrector": corrector,
                  "special": special, "inner_tol": t_in, "solver": solver, "block_stage": block_stage,
                  "corrected": corrected}
    return step


def circle_markers(centre, radius: float, spacing: float):
    """Markers on a circle, about ``spacing`` apart (closed)."""
    m = max(8, int(np.ceil(2.0 * np.pi * radius / spacing)))
    th = 2.0 * np.pi * np.arange(m) / m
    return np.stack([centre[0] + radius * np.cos(th), centre[1] + radius * np.sin(th)], 1)


# --------------------------------------------------------------------------- strong coupling (I3)

def make_ib_fsi(grid: Grid, nu: float, dt: float, bc, model, marker_dofs, active, rho_f: float,
                rho_inf: float = 0.5, nl_tol: float = 1e-7, nl_maxit: int = 20, freeze_geometry: bool = False,
                **step_kw):
    """Goza & Colonius (2017)-style strong coupling of a finite-element structure (``solid.Model``) with the
    marker IB of :func:`make_ib_step`.

    ``marker_dofs`` (M, n): the structural unknowns of the markers' positions (the nodes are the markers);
    ``active`` (M,): markers in the constraint. Structure: generalized-alpha (``rho_inf``), loads ``model.load``
    plus the fluid's ``-rho_f h^n (F_1/2 + F_2)/dt`` on the markers' unknowns.

    Stage 1 takes the structure's predictor (no iteration); stage 2 iterates on (F_2, q): each iteration
    linearizes the structure at the current iterate (tangent ``K^ = (1 - am)/(beta dt^2) M + (1 - af) K``) and
    solves ``(B + c S^T K^-1 S) F_2 = rhs`` by CG on the markers, then updates ``q`` and the marker geometry,
    until ``|dq| / |X| <= nl_tol`` on the markers.

    ``freeze_geometry`` (K-IB diagnosis, default off; block solver only): every stage-2 iteration keeps the markers
    at the structure's predictor positions (E and E^T frozen over the step) while q is updated as usual.

    Returns ``fsi`` with ``fsi.step(state, imm, t)``: ``state = (u, phi, q, v, a, F2)`` -> ``(state, info)``.
    """
    from ..structures import solid
    step0 = make_ib_step(grid, nu, dt, bc, **step_kw)
    P = step0.parts
    fill, rhs, immersed, project, p0, constrain = (P[k] for k in ("fill", "rhs", "immersed", "project", "p0",
                                                                     "constrain"))
    inflow_factor, corrector = P["inflow_factor"], P["corrector"]
    ib_tol = step_kw.get("ib_tol", 1e-10)
    ib_maxit = step_kw.get("ib_maxiter", 200)
    special, t_in = P["special"], P["inner_tol"]
    marker_precond = step_kw.get("marker_precond")
    flexible = step_kw.get("inner_tol") is not None
    h = grid.h
    n = grid.ndim
    g = solid.galpha(rho_inf)
    am, af, gamma, beta = g["am"], g["af"], g["gamma"], g["beta"]
    mmat = jnp.asarray(solid.mass_matrix(model))
    fixed = np.asarray(model.fixed)
    fixed_j = jnp.asarray(fixed)
    free = np.flatnonzero(~fixed)
    load = model.load if model.load is not None else (lambda t: jnp.zeros(model.n))
    mdofs = np.asarray(marker_dofs)
    act = np.asarray(active, bool)
    M = mdofs.shape[0]
    smat = np.zeros((model.n, M * n))                   # marker forces (M*n) -> structural unknowns
    for j in range(M):
        for d in range(n):
            if act[j]:
                smat[mdofs[j, d], j * n + d] = 1.0
    Smat = jnp.asarray(smat)
    Sf = Smat[free]
    c0 = rho_f * h ** n / dt
    c1 = gamma / (beta * dt)
    actj = jnp.asarray(act)[:, None]

    def accel(qn1, q, v, a):
        return (qn1 - q - dt * v - dt * dt * (0.5 - beta) * a) / (beta * dt * dt)

    def velocity(qn1, q, v, a):
        return v + dt * ((1.0 - gamma) * a + gamma * accel(qn1, q, v, a))

    def factors(t):
        if inflow_factor is None:
            return None, None
        return inflow_factor(t), inflow_factor(t + dt)

    def fluid_ops(imm):
        mu = poisson_weights(imm, grid)
        live = jnp.logical_not(dead_cells(mu))
        return mu, live, make_preconditioner(mu, h, "mg", grid.periodic)

    def stage_a(u, phi, imm, q, v, a, F2prev, t):
        now, new = factors(t)
        mu, live, approx = fluid_ops(imm)
        qp = jnp.where(fixed_j, q, q + dt * v + dt * dt * (0.5 - beta) * a)
        vp = jnp.where(fixed_j, 0.0, velocity(qp, q, v, a))
        X1, V1 = qp[mdofs], vp[mdofs]
        r0 = rhs(u, imm, now)
        f1 = tuple(x + dt * y for x, y in zip(u, r0))
        mixed1, u1, phi1, it1 = project(immersed(f1, imm, h, new), imm, mu, live, phi, approx)
        mk = MarkerSet(X1, V1, V1, jnp.asarray(act), F2prev)
        u1, F1, phiF1, k1 = constrain(u1, mu, live, approx, mk, V1)
        r1 = rhs(u1, imm, new)
        field, w = corrector_input(u, u1, r1, dt, imm, h, lambda f, imm_, h_: immersed(f, imm_, h_, new),
                                   corrector)
        mixed2, u2s, phi2, it2 = project(field, imm, mu, live, 0.5 * phi1, approx)
        stages = {"f1": f1, "mixed1": mixed1, "u1": u1, "phi1": phi1, "w": w, "mixed2": mixed2, "phi2": phi2,
                  "F1": F1, "phiF1": phiF1, "iterations": jnp.stack([it1, it2]), "k1": k1}
        return u2s, qp, stages

    def outer(u2s, imm, qk, q, v, a, F1, F2, t):
        mu, live, approx = fluid_ops(imm)
        X = qk[mdofs]
        tr = Transfer(grid, X)
        ak = accel(qk, q, v, a)
        V = jnp.where(actj, velocity(qk, q, v, a)[mdofs], 0.0)
        qa = (1.0 - af) * qk + af * q
        ta = t + (1.0 - af) * dt
        R0 = (mmat @ ((1.0 - am) * ak + am * a) + solid.internal_force(model, qa) - load(ta)
              + c0 * (Smat @ (0.5 * F1.reshape(-1))))
        kt = mmat * ((1.0 - am) / (beta * dt * dt)) + (1.0 - af) * solid.stiffness(model, qa)
        cho = jax.scipy.linalg.cho_factor(kt[np.ix_(free, free)])

        def kinv(r_free):
            return jax.scipy.linalg.cho_solve(cho, r_free)

        def apply(F):
            F = jnp.where(actj, F, 0.0)
            pe, _ = p0(tr.spread(F), mu, live, approx)
            out = tr.interp(pe) + c0 * c1 * (Sf.T @ kinv(Sf @ F.reshape(-1))).reshape(M, n)
            return jnp.where(actj, out, 0.0)

        b = V - c1 * (Sf.T @ kinv(R0[free])).reshape(M, n) - tr.interp(u2s)
        b = jnp.where(actj, b, 0.0)
        if not special:
            F2n, kk = cg_markers(apply, b, jnp.where(actj, F2, 0.0), ib_tol, ib_maxit)
        else:
            def apply_c(F):
                F = jnp.where(actj, F, 0.0)
                pe, _, it = p0(tr.spread(F), mu, live, approx, t_in, True)
                out = tr.interp(pe) + c0 * c1 * (Sf.T @ kinv(Sf @ F.reshape(-1))).reshape(M, n)
                return jnp.where(actj, out, 0.0), it

            if marker_precond is None:
                minv = lambda r: r   # noqa: E731
            else:
                # the structure's part of the marker operator, exactly (dense, marker sized)
                cm = c0 * c1 * (Sf.T @ jax.vmap(kinv, in_axes=1, out_axes=1)(Sf))
                minv = marker_precond(X, jnp.asarray(act), cm)
            F2n, kk, inner = pcg_markers(apply_c, b, jnp.where(actj, F2, 0.0), minv, ib_tol, ib_maxit,
                                         flexible=flexible)
            kk = jnp.stack([kk, inner])
        dq_free = -kinv(R0[free] + c0 * (Sf @ F2n.reshape(-1)))
        dq = jnp.zeros(model.n).at[free].set(dq_free)
        rel = jnp.sqrt(jnp.sum(dq[mdofs] ** 2)) / jnp.maximum(jnp.sqrt(jnp.sum(X ** 2)), 1e-30)
        return qk + dq, F2n, kk, rel

    def finish(u2s, stages, imm, qn, qk, q, v, a, F2, t):
        now, new = factors(t)
        mu, live, approx = fluid_ops(imm)
        tr = Transfer(grid, qk[mdofs])                   # the geometry the last constraint was solved on
        if special:
            pe, phiF2, it_f = p0(tr.spread(jnp.where(actj, F2, 0.0)), mu, live, approx, t_in, True)
            stages = dict(stages, final_inner=it_f)
        else:
            pe, phiF2 = p0(tr.spread(jnp.where(actj, F2, 0.0)), mu, live, approx)
        u2 = tuple(x + y for x, y in zip(u2s, pe))
        an = jnp.where(fixed_j, 0.0, accel(qn, q, v, a))
        vn = jnp.where(fixed_j, 0.0, velocity(qn, q, v, a))
        stages = dict(stages, u2=u2, F2=F2, phiF2=phiF2)
        return fill(u2, new), 2.0 * stages["phi2"], qn, vn, an, stages

    solver = P["solver"]
    block_stage = P["block_stage"]
    if freeze_geometry and solver != "block":
        raise ValueError("freeze_geometry: the block solver only (a K-IB diagnosis)")

    def stage_a_block(u, phi, imm, q, v, a, F2prev, t):
        now, new = factors(t)
        mu, live, approx = fluid_ops(imm)
        qp = jnp.where(fixed_j, q, q + dt * v + dt * dt * (0.5 - beta) * a)
        vp = jnp.where(fixed_j, 0.0, velocity(qp, q, v, a))
        X1, V1 = qp[mdofs], vp[mdofs]
        r0 = rhs(u, imm, now)
        f1 = tuple(x + dt * y for x, y in zip(u, r0))
        mk = MarkerSet(X1, V1, V1, jnp.asarray(act), F2prev)
        mixed1, u1, phi1, F1, k1 = block_stage(immersed(f1, imm, h, new), imm, mu, live, approx, mk, V1, phi)
        r1 = rhs(u1, imm, new)
        field, w = corrector_input(u, u1, r1, dt, imm, h, lambda f, imm_, h_: immersed(f, imm_, h_, new),
                                   corrector)
        mixed2 = P["corrected"](field, imm, live)
        stages = {"f1": f1, "mixed1": mixed1, "u1": u1, "phi1": phi1, "w": w, "mixed2": mixed2,
                  "F1": F1, "phiF1": jnp.zeros_like(phi1), "iterations": jnp.stack([0, 0]), "k1": k1}
        return field, qp, stages, 0.5 * phi1

    def outer_block(field, imm, qk, q, v, a, F1, F2, phi_g, t, qx):
        mu, live, approx = fluid_ops(imm)
        X = qx[mdofs]
        ak = accel(qk, q, v, a)
        V = jnp.where(actj, velocity(qk, q, v, a)[mdofs], 0.0)
        qa = (1.0 - af) * qk + af * q
        ta = t + (1.0 - af) * dt
        R0 = (mmat @ ((1.0 - am) * ak + am * a) + solid.internal_force(model, qa) - load(ta)
              + c0 * (Smat @ (0.5 * F1.reshape(-1))))
        kt = mmat * ((1.0 - am) / (beta * dt * dt)) + (1.0 - af) * solid.stiffness(model, qa)
        cho = jax.scipy.linalg.cho_factor(kt[np.ix_(free, free)])

        def kinv(r_free):
            return jax.scipy.linalg.cho_solve(cho, r_free)

        cm = c0 * c1 * (Sf.T @ jax.vmap(kinv, in_axes=1, out_axes=1)(Sf))
        a_m = jnp.repeat(jnp.asarray(act), n)
        cm = jnp.where(a_m[:, None] & a_m[None, :], cm, 0.0)
        Vt = V - c1 * (Sf.T @ kinv(R0[free])).reshape(M, n)
        mk = MarkerSet(X, Vt, Vt, jnp.asarray(act), F2)
        _, u2, phi2, F2n, kk = block_stage(field, imm, mu, live, approx, mk, Vt, phi_g, C=cm)
        dq_free = -kinv(R0[free] + c0 * (Sf @ F2n.reshape(-1)))
        dq = jnp.zeros(model.n).at[free].set(dq_free)
        rel = jnp.sqrt(jnp.sum(dq[mdofs] ** 2)) / jnp.maximum(jnp.sqrt(jnp.sum(X ** 2)), 1e-30)
        return qk + dq, F2n, kk, rel, u2, phi2

    def finish_block(u2, phi2, stages, qn, q, v, a, F2, t):
        now, new = factors(t)
        an = jnp.where(fixed_j, 0.0, accel(qn, q, v, a))
        vn = jnp.where(fixed_j, 0.0, velocity(qn, q, v, a))
        stages = dict(stages, u2=u2, F2=F2, phi2=phi2, phiF2=jnp.zeros_like(phi2), final_inner=0)
        return fill(u2, new), 2.0 * phi2, qn, vn, an, stages

    def outer_block3(field, imm, qk, q, v, a, F1, F2, phi_g, t, qx):
        """block3 (option (ii)): the structure's update solved with (phi, F) as a third
        block of the FGMRES, the added mass c0 c1 Sf B~^-1 Sf^T in the preconditioner; Kt is not inverted."""
        from . import block_fgmres
        mu, live, approx = fluid_ops(imm)
        X = qx[mdofs]
        ak = accel(qk, q, v, a)
        V = jnp.where(actj, velocity(qk, q, v, a)[mdofs], 0.0)
        qa = (1.0 - af) * qk + af * q
        ta = t + (1.0 - af) * dt
        R0 = (mmat @ ((1.0 - am) * ak + am * a) + solid.internal_force(model, qa) - load(ta)
              + c0 * (Smat @ (0.5 * F1.reshape(-1))))
        kt = mmat * ((1.0 - am) / (beta * dt * dt)) + (1.0 - af) * solid.stiffness(model, qa)
        minv_b = marker_precond(X, jnp.asarray(act), None)
        mixed = P["corrected"](field, imm, live)
        u2, phi2, F2n, dqf, its, vc, rt = block_fgmres.solve_stage3(
            grid, mu, live, approx, X, jnp.asarray(act), mixed, imm.sigma, V, kt[np.ix_(free, free)], Sf, c0, c1,
            R0[free], minv_b, phi_g, F2, ib_tol, step_kw.get("block_m", 10), step_kw.get("block_cycles", 20),
            step_kw.get("block_vcycles", 1))
        dq = jnp.zeros(model.n).at[free].set(dqf)
        rel = jnp.sqrt(jnp.sum(dq[mdofs] ** 2)) / jnp.maximum(jnp.sqrt(jnp.sum(X ** 2)), 1e-30)
        return qk + dq, F2n, jnp.stack([its, vc, rt]), rel, u2, phi2

    j_stage_a, j_outer, j_finish = jax.jit(stage_a), jax.jit(outer), jax.jit(finish)
    if solver == "block":
        j_stage_a, j_outer, j_finish = jax.jit(stage_a_block), jax.jit(outer_block), jax.jit(finish_block)
    if solver == "block3":
        j_stage_a, j_outer, j_finish = jax.jit(stage_a_block), jax.jit(outer_block3), jax.jit(finish_block)

    class _FSI:
        pass

    fsi = _FSI()

    def step(state, imm, t):
        if solver in ("block", "block3"):
            return step_block(state, imm, t)
        u, phi, q, v, a, F2 = state
        t = jnp.asarray(t)
        u2s, qp, stages = j_stage_a(u, phi, imm, q, v, a, F2, t)
        qk = qp
        krylov, rels, inner_l = [], [], []
        converged = False
        qn = qk
        its = 0
        for its in range(1, nl_maxit + 1):
            qn, F2, kk, rel = j_outer(u2s, imm, qk, q, v, a, stages["F1"], F2, t)
            kk = np.asarray(kk)
            if kk.ndim:
                krylov.append(int(kk[0]))
                inner_l.append(int(kk[1]))
            else:
                krylov.append(int(kk))
            rels.append(float(rel))
            if not np.isfinite(rels[-1]):
                break
            if rels[-1] <= nl_tol:
                converged = True
                break
            qk = qn
        u, phi, qn2, vn, an, stages = j_finish(u2s, stages, imm, qn, qk, q, v, a, F2, t)
        k1 = np.asarray(stages["k1"]).reshape(-1)
        poisson = None
        if special:
            # every Poisson CG iteration (one V-cycle each): the two base projections, stage 1 (its Krylov and
            # its final correction), stage 2 (every multiply) and the final correction
            poisson = (int(np.sum(np.asarray(stages["iterations"]))) + int(k1[1]) + sum(inner_l)
                       + int(stages["final_inner"]))
        info = {"nonlinear": its, "krylov": krylov, "stage1_krylov": int(k1[0]), "inner": inner_l,
                "poisson_iterations": poisson, "rel": rels,
                "converged": converged, "stages": stages}
        return (u, phi, qn2, vn, an, F2), info

    def step_block(state, imm, t):
        u, phi, q, v, a, F2 = state
        t = jnp.asarray(t)
        field, qp, stages, phi_g = j_stage_a(u, phi, imm, q, v, a, F2, t)
        qk = qp
        krylov, vcyc, rels, trues = [], [], [], []
        converged = False
        its = 0
        for its in range(1, nl_maxit + 1):
            qn, F2, kk, rel, u2, phi2 = j_outer(field, imm, qk, q, v, a, stages["F1"], F2, phi_g, t,
                                                qp if freeze_geometry else qk)
            kk = np.asarray(kk)
            krylov.append(int(kk[0]))
            vcyc.append(int(kk[1]))
            trues.append(float(kk[2]))
            rels.append(float(rel))
            phi_g = phi2
            if not np.isfinite(rels[-1]):
                break
            if rels[-1] <= nl_tol:
                converged = True
                break
            qk = qn
        u, phi, qn2, vn, an, stages = j_finish(u2, phi2, stages, qn, q, v, a, F2, t)
        k1 = np.asarray(stages["k1"]).reshape(-1)
        info = {"nonlinear": its, "krylov": krylov, "stage1_krylov": int(k1[0]), "inner": vcyc,
                "poisson_iterations": int(k1[1]) + sum(vcyc), "rel": rels, "converged": converged,
                "true_residual": max([float(k1[2])] + trues), "stages": stages}
        return (u, phi, qn2, vn, an, F2), info

    fsi.step = step
    fsi.marker_dofs = mdofs
    fsi.active = act
    fsi.c0 = c0
    return fsi
