"""Several self-propelled deforming bodies in one flow: the Schur complement on all their rigid degrees of freedom.

The step of :func:`fluidcraft.ref.free_body._make_deforming_step` for ``N`` bodies. Each
body ``b`` is a :class:`fluidcraft.ref.free_body.DeformingBody` with its own ``measure`` (its prescribed deformation;
a time offset is the caller's: ``measure_b(x, yaw, t) = measure(x, yaw, t + tau_b)``), density ratio and
generalized external force (4 or 6 components, the same number for every body).

* **Ownership**: a face (and a cell centre) belongs to the body with the strictly smallest signed distance, the
  first body on ties (the rule of :func:`fluidcraft.cuda.rigid3d.immersion_of`). The combined distance, normal and
  deformation velocity are the owner's; mu0, the weak-link pinning, mu1 n and sigma are formed on the combined
  fields, as for one body beside walls.
* **Modes**: the rigid modes of body ``b`` about its centre, masked to the faces it owns, all bodies' modes in one
  column (``j = sum_{a<b} m_a + k``). The mass matrix is block diagonal; ``u_def`` is made free of each body's
  rigid momentum (one solve with the block-diagonal matrix).
* **Impulse**: the mixing part ``<e_j, mixed - reference>``, the pressure part ``<own_c(b(j)) phi, D(mu0 e_j)>``
  with the unmasked rigid mode, as :func:`fluidcraft.ref.free_body._make_deforming_step`.
* **Coupling**: the added-mass matrix ``d_imp[j, k] = dQ_j / dv_k`` is a full ``m x m`` matrix (a body's motion
  changes the pressure on the others); one dense solve per stage.

The state is ``(u, phi, xcs, q, q_prev, orientations, t[, extra])``: ``xcs`` one centre per body, ``q`` the
generalized velocities of all bodies in a row, ``orientations`` one yaw per body. With one body every operation is
that of ``_make_deforming_step`` with ``walls=None``, ``mode="schur"``, ``immerse=mix``, ``corrector="once"`` and
no closure (``tests/suite/test_school3d.py`` checks the bits).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from . import ops
from .bdim import immersion, kern0, mix, with_body
from .bdim import divergence_source
from .free_body import momentum_free
from .boundary import convection_for
from .free_body import (DeformingBody, InfluencePolicy, _matvec, _pin_weak_cells, _stage_solve, _WEAK,
                       rigid_modes, solvers)
from .fringe import Fringe, make_mask
from .grid import Grid
from .poisson import dead_cells, solve_weighted_batched
from .stepper import make_rhs


def _dot(a, b, vol):
    return vol * sum(ops.fixed_sum(x * y) for x, y in zip(a, b))


def group_centre(xcs):
    """The middle of the bounding box of the bodies' centres (one body: its centre, the same bits)."""
    out = []
    for e in range(len(xcs[0])):
        lo = hi = xcs[0][e]
        for xc in xcs[1:]:
            lo = jnp.minimum(lo, xc[e])
            hi = jnp.maximum(hi, xc[e])
        out.append(0.5 * (lo + hi))
    return tuple(out)


def combine(smps) -> dict:
    """The bodies' samples (:class:`fluidcraft.ref.bdim.Sample`, one per body) on one grid: per face set the strictly
    nearest body's distance, normal and deformation velocity and its index (``owner``, first body on ties), the
    same at the centres (``owner_c``), and the largest extent."""
    nb, n = len(smps), len(smps[0].dist)
    dist, normal, vel, owner = [], [], [], []
    for d in range(n):
        best, nr, vv = smps[0].dist[d], tuple(smps[0].normal[d]), smps[0].velocity[d]
        idx = jnp.zeros(best.shape, jnp.int32)
        for b in range(1, nb):
            o = smps[b].dist[d] < best
            best = jnp.where(o, smps[b].dist[d], best)
            nr = tuple(jnp.where(o, a, c) for a, c in zip(smps[b].normal[d], nr))
            vv = jnp.where(o, smps[b].velocity[d], vv)
            idx = jnp.where(o, b, idx)
        dist.append(best)
        normal.append(nr)
        vel.append(vv)
        owner.append(idx)
    dist_c, idx_c = smps[0].dist_c, jnp.zeros(smps[0].dist_c.shape, jnp.int32)
    for b in range(1, nb):
        o = smps[b].dist_c < dist_c
        dist_c = jnp.where(o, smps[b].dist_c, dist_c)
        idx_c = jnp.where(o, b, idx_c)
    extent = smps[0].extent
    for smp in smps[1:]:
        extent = jnp.maximum(extent, smp.extent)
    return {"dist": tuple(dist), "normal": tuple(normal), "velocity": tuple(vel), "dist_c": dist_c,
            "owner": tuple(owner), "owner_c": idx_c, "extent": extent}


def shifted(measure, tau: float):
    """``measure`` with its time offset by ``tau`` (a body whose prescribed deformation runs ``tau`` ahead)."""
    if tau == 0.0:
        return measure

    def out(xc, yaw, t):
        return measure(xc, yaw, t + tau)

    for key in ("window", "reach", "radius"):
        if hasattr(measure, key):
            setattr(out, key, getattr(measure, key))
    return out


def school_fringe(step, grid: Grid, fringe: Fringe, dt: float, body: int | None = None):
    """``step`` with the following window of :mod:`fluidcraft.ref.fringe` about the group centre (state[2] holds the
    centres), or about body ``body``'s centre (``Swim3D(fringe_body=...)``)."""
    mask = make_mask(grid, fringe, dt)

    def wrapped(state):
        m = mask(group_centre(state[2]) if body is None else tuple(state[2][body]))
        u = tuple(a * b for a, b in zip(state[0], m))
        return step((u,) + tuple(state[1:]))

    return wrapped


def initial_extra(grid: Grid, modes: int):
    """The state entry of a step with ``influence`` (as :func:`fluidcraft.ref.free_body.initial_extra`, deforming)."""
    return {"k": jnp.asarray(0, dtype=jnp.int32), "inf": jnp.zeros((modes,) + tuple(grid.shape))}


def make_school_step(grid: Grid, nu: float, dt: float, bodies, eps_cells: float = 1.0, tol: float = 1e-10,
                     maxiter: int = 500, diagnostics: bool = False, influence: InfluencePolicy | None = None,
                     convection=None, power: bool = False, poisson=None):
    """Heun step of the field and ``len(bodies)`` self-propelled deforming bodies (module docstring).

    ``power`` (with ``diagnostics``): ``info["work"]``, the work each body does on the fluid over the step over
    rho_f: per stage the body's velocity at the end of the stage times
    the impulse it gives the field, rigid part ``sum_j v_j Q_j`` plus deformation part ``<u_def,b, mixed - reference>
    + <(1 - mu0) u_def,b, G phi>`` with the stage's final mixed field and potential (the pressure part in the form
    that is local to the band; for a rigid mode it is the impulse's ``<D(mu0 e), phi>``), combined over the step as
    the impulses are (``0.5 W_1 + W_2``). The state is not changed.

    ``poisson`` (default None: unchanged; not with ``influence``): a solver with the signature of
    ``solve_weighted`` for the stacked solves, run with ``jax.vmap`` (:func:`fluidcraft.ref.free_body.solvers`);
    :func:`fluidcraft.ref.adjoint.solve_weighted_diff` makes the step differentiable."""
    bodies = list(bodies)
    nb = len(bodies)
    if nb < 1:
        raise ValueError("at least one body")
    if grid.ndim != 3:
        raise NotImplementedError("the school step is written for 3D grids")
    mb = len(bodies[0].force)
    if mb not in (4, 6) or any(len(b.force) != mb for b in bodies):
        raise ValueError("every body needs 4 or 6 force components, the same number for all")
    if any(b.sigma != bodies[0].sigma or b.weak_link != bodies[0].weak_link for b in bodies):
        raise ValueError("sigma and weak_link must be the same for every body")
    sigma_on, weak_link = bodies[0].sigma, bodies[0].weak_link
    h, n = grid.h, grid.ndim
    vol = h ** n
    eps = eps_cells * h
    if poisson is not None and influence is not None:
        raise ValueError("poisson is an option of the path without influence")
    solve_many = solvers(poisson)[1]
    link_sweeps = 4 * int(math.ceil(eps_cells)) + 2
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    dtype = faces[0][0].dtype
    period = tuple(length if p else None for length, p in zip(grid.lengths, grid.periodic))
    m = nb * mb
    s_vec = jnp.asarray([float(b.density_ratio) for b in bodies for _ in range(mb)])
    force = jnp.asarray([float(f) for b in bodies for f in b.force])
    single = nb == 1
    s1 = float(bodies[0].density_ratio)
    rhs = make_rhs(h, nu, convection_for(grid, convection))

    def shape(xcs, orientations, t):
        smps = [b.measure(xc, o, t) for b, xc, o in zip(bodies, xcs, orientations)]
        if single:
            smp = smps[0]
            dist, normal, vel = tuple(smp.dist), tuple(smp.normal), tuple(smp.velocity)
            dist_c = smp.dist_c
            owns = [tuple(jnp.ones(grid.shape, dtype) for _ in range(n))]
            owns_c = [jnp.ones(grid.shape, dtype)]
            extent = smp.extent
        else:
            cmb = combine(smps)
            dist, normal, vel, dist_c = cmb["dist"], cmb["normal"], cmb["velocity"], cmb["dist_c"]
            owner, idx_c = cmb["owner"], cmb["owner_c"]
            owns = [tuple((owner[d] == b).astype(dtype) for d in range(n)) for b in range(nb)]
            owns_c = [(idx_c == b).astype(dtype) for b in range(nb)]
            extent = cmb["extent"]
        fluid_c = kern0(dist_c / eps)
        rigid, modes, own_of = [], [], []
        for b in range(nb):
            r = rigid_modes(faces, xcs[b], period)
            if mb == 4:
                r = [*r[:3], r[5]]
            rigid += r
            modes += [tuple(o * c for o, c in zip(owns[b], e)) for e in r]
            own_of += [owns_c[b]] * mb
        mu0 = tuple(kern0(dd / eps) for dd in dist)
        if weak_link > 0.0:
            mu0 = _pin_weak_cells(mu0, fluid_c, weak_link, link_sweeps)
        weight = tuple(1.0 - mm for mm in mu0)
        if single:
            udef = tuple(o * v for o, v in zip(owns[0], vel))
        else:
            udef = vel
        free, c, mass = momentum_free(udef, modes, weight, vol)
        if sigma_on:
            sigma = (owns_c[0] if single else jnp.ones(grid.shape, dtype)) * divergence_source(udef, dist_c, eps, h)
        else:
            sigma = jnp.zeros(grid.shape, dtype)
        if power:
            udef_b = [tuple(o * v for o, v in zip(owns[b], free)) for b in range(nb)]
        else:
            udef_b = None
        return {"udef_b": udef_b, "owns_c": owns_c,
                "dist": dist, "normal": normal, "mu0": mu0, "fluid_c": fluid_c, "own_c": own_of, "rigid": rigid,
                "modes": modes, "udef": free, "sigma": sigma, "correction": c, "mass": mass, "extent": extent}

    def immersed(shp, q):
        bvel = tuple(sum(q[k] * shp["modes"][k][d] for k in range(m)) + shp["udef"][d] for d in range(n))
        imm = immersion(shp["dist"], shp["normal"], bvel, eps, shp["sigma"])
        if weak_link > 0.0:
            import dataclasses

            mu1n = tuple(tuple(jnp.where(mm == 0.0, 0.0, cc) for cc in row) for mm, row in zip(shp["mu0"], imm.mu1n))
            imm = dataclasses.replace(imm, mu0=shp["mu0"], mu1n=mu1n)
        return imm

    def impulse(imm, shp, mixed, f, phi):
        mix_part = jnp.stack([_dot(e, tuple(a - b for a, b in zip(mixed, f)), vol) for e in shp["modes"]])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(oc * phi * ops.divergence(tuple(mm * cc for mm, cc in zip(imm.mu0, e)), h))
            for oc, e in zip(shp["own_c"], shp["rigid"])])
        return mix_part + pres_part

    def stage(f_in, f_ref, base, coef, q_base, shp, v_star, q_n, mass_n, q_half, phi0, store=None, solve_now=True):
        imm = immersed(shp, v_star)
        g = mix(f_in, imm, h)
        mixed = g if base is None else tuple(a + coef * b for a, b in zip(base, g))
        zero = tuple(jnp.zeros_like(cc) for cc in f_in)
        ws = [tuple(coef * cc for cc in mix(zero, with_body(imm, e), h)) for e in shp["modes"]]
        live = jnp.logical_not(dead_cells(imm.mu0))
        rhs0 = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
        fluid = jnp.where(live, shp["fluid_c"], 0.0)
        imbalance = ops.fixed_sum(rhs0)
        rhs0 = jnp.where(live, rhs0 - (imbalance / ops.fixed_sum(fluid)) * fluid, 0.0)
        rhs_all = jnp.stack([rhs0] + [jnp.where(live, ops.divergence(w, h), 0.0) for w in ws])
        if influence is None:
            x0 = jnp.stack([phi0] + [jnp.zeros_like(phi0) for _ in ws])
            phis, iters, res = solve_many(rhs_all, imm.mu0, h, x0=x0, tol=tol, maxiter=maxiter)
            per_unit = None
        else:
            phis, iters, res = _stage_solve(rhs_all, imm.mu0, h, phi0, tol, maxiter, influence, store, coef,
                                            solve_now)
            per_unit = phis[1:] / coef
        phi = phis[0]
        u = tuple(a - mm * b for a, mm, b in zip(mixed, imm.mu0, ops.gradient(phi, h)))
        imp = impulse(imm, shp, mixed, f_ref, phi)
        responses = [(w, phis[1 + k]) for k, w in enumerate(ws)]
        d_imp = jnp.stack([
            impulse(imm, shp, tuple(a + b for a, b in zip(f_ref, w)), f_ref, phi_k)
            for w, phi_k in responses], axis=1)
        q_end = q_base + coef * v_star
        if single:
            residual = ((s1 - 1.0) * (_matvec(shp["mass"], q_end) - _matvec(mass_n, q_n)) / dt
                        + (q_half + imp) / dt - force)
            jac = coef * (s1 - 1.0) * shp["mass"] / dt + d_imp / dt
        else:
            residual = ((s_vec - 1.0) * (_matvec(shp["mass"], q_end) - _matvec(mass_n, q_n)) / dt
                        + (q_half + imp) / dt - force)
            jac = (coef * (s_vec - 1.0))[:, None] * shp["mass"] / dt + d_imp / dt
        dv = jnp.linalg.solve(jac, -residual)
        grads = [ops.gradient(pk, h) for _, pk in responses]
        u = tuple(ud + sum(dv[k] * (w[d] - imm.mu0[d] * gk[d])
                           for k, ((w, _), gk) in enumerate(zip(responses, grads)))
                  for d, ud in enumerate(u))
        phi = phi + sum(dv[k] * pk for k, (_, pk) in enumerate(responses))
        strength = None
        for d in range(n):
            mm = jnp.maximum(imm.mu0[d], jnp.roll(imm.mu0[d], -1, axis=d))
            strength = mm if strength is None else jnp.maximum(strength, mm)
        weakest = jnp.min(jnp.where(live, strength, jnp.inf))
        weak_rhs = jnp.max(jnp.where(live & (strength < _WEAK), jnp.abs(rhs0), 0.0))
        if power:
            mixed_end = tuple(a + sum(dv[k] * w[d] for k, (w, _) in enumerate(responses)) for d, a in enumerate(mixed))
            v_end, q_end_imp = v_star + dv, imp + _matvec(d_imp, dv)
            work = []
            for b in range(nb):
                ub = shp["udef_b"][b]
                # the pressure part localized to the band: <(1 - mu0) u_def, G phi>, which for a divergence-free
                # field is the rigid modes' <D(mu0 e), phi>
                gphi = ops.gradient(phi, h)
                dpart = (_dot(ub, tuple(a - c for a, c in zip(mixed_end, f_ref)), vol)
                         + _dot(tuple((1.0 - mm) * cc for mm, cc in zip(imm.mu0, ub)), gphi, vol))
                rpart = sum(v_end[b * mb + k] * q_end_imp[b * mb + k] for k in range(mb))
                work.append(rpart + dpart)
            stage_work = jnp.stack(work)
        else:
            stage_work = jnp.zeros(nb)
        return (u, phi, v_star + dv, imp + _matvec(d_imp, dv),
                (iters, res, imbalance * vol, weakest, weak_rhs, stage_work), per_unit)

    def advance(xcs, orientations, frame):
        new_x, new_o = [], []
        for b in range(nb):
            o = b * mb
            new_x.append(tuple(cc + dt * frame[o + k] for k, cc in enumerate(xcs[b])))
            new_o.append(orientations[b] + dt * frame[o + mb - 1])
        return tuple(new_x), tuple(new_o)

    def step(state):
        u, phi, xcs, q, q_prev, orientations, t = state[:7]
        if influence is not None:
            ext = state[7]
            store, solve1 = ext["inf"], influence.stage1_solves(ext["k"])
        else:
            store, solve1 = None, True
        zq = jnp.zeros_like(q)
        shp0 = shape(xcs, orientations, t)
        f1 = tuple(a + dt * b for a, b in zip(u, rhs(u)))
        v1_star = 2.0 * q - q_prev if influence is not None and influence.predict else q
        u1, phi1, q1, imp1, st1, x1 = stage(f1, f1, None, 1.0, zq, shp0, v1_star, q, shp0["mass"], zq, phi,
                                            store, solve1)
        frame0 = q - shp0["correction"]
        xcs1, orient1 = advance(xcs, orientations, frame0)
        t1 = t + dt
        shp1 = shape(xcs1, orient1, t1)
        r1 = rhs(u1)
        w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
        f_in = tuple(a + dt * c for a, c in zip(u, r1))
        base, coef, q_base = tuple(0.5 * a for a in u1), 0.5, 0.5 * q1
        v2_star = 2.0 * q1 - q
        solve2 = True if influence is None else influence.stage2_solves(ext["k"])
        u2, phi2, v2, imp2, st2, x2 = stage(f_in, w, base, coef, q_base, shp1, v2_star, q,
                                            shp0["mass"], 0.5 * imp1, 0.5 * phi1, x1, solve2)
        q2 = q_base + coef * v2
        frame = 0.5 * (frame0 + q2 - shp1["correction"])
        xcs_next, orient_next = advance(xcs, orientations, frame)
        new = (u2, 2.0 * phi2, xcs_next, q2, q, orient_next, t1)
        if influence is not None:
            new = new + (dict(ext, k=ext["k"] + 1, inf=x2),)
        if not diagnostics:
            return new
        info = {"cg_iterations": jnp.stack([st1[0], st2[0]]),
                "cg_residual": jnp.stack([st1[1], st2[1]]),
                "net_source": jnp.stack([st1[2], st2[2]]),
                "weakest_cell": jnp.stack([st1[3], st2[3]]),
                "weak_rhs": jnp.stack([st1[4], st2[4]]),
                "correction": jnp.stack([shp0["correction"], shp1["correction"]]),
                "frame_velocity": frame,
                "extent": jnp.maximum(shp0["extent"], shp1["extent"]),
                "momentum": jnp.stack([vol * ops.fixed_sum(cc) for cc in u2])}
        if power:
            info["work"] = 0.5 * st1[5] + st2[5]
        return new, info

    step.shape = shape
    return step


__all__ = ["DeformingBody", "combine", "group_centre", "shifted", "initial_extra", "make_school_step", "school_fringe"]
