"""A free deforming body on a composite grid that follows it.

The coarsest level of a :class:`fluidcraft.ref.nested.NestedGrid` grid is a periodic box in the lab frame,
with the damping zone of a following window (:mod:`fluidcraft.ref.fringe`) if one is given. The finer
levels are boxes around the body. The whole nest follows the body centre by whole cells of the
coarsest level (:class:`Follow`): the coarsest level is relabelled (``jnp.roll``, exact), each patch
is rolled by its own ``2^k`` cells and the strip that appears at its leading side is interpolated
from its parent (:func:`make_shift`). The boxes keep their place in the index space of the
coarsest level, so every index table of :mod:`fluidcraft.ref.nested` stays static; the state carries
the number of base cells the grid has moved.

The step (:class:`NestedBody`) is the Heun step of :func:`fluidcraft.ref.free_body._make_deforming_step`
written on a list of levels:

* the geometry, the BDIM mixing, the momentum-free deformation velocity, the mass matrix, the
  divergence source and the impulses live on level 0 (the finest), where the body and its band are;
* the pressure and the influence functions of the rigid modes are solved on the whole composite
  grid (:class:`fluidcraft.ref.nested.CompositeProjection`, one batched solve of ``1 + modes`` right-hand sides),
  so the Schur complement holds the added mass of the body in the whole box, not in its patch;
* the pressure impulse ``<D(mu0 e_j), phi>`` is summed on level 0: ``D(mu0 e_j) = D((mu0 - 1) e_j)``
  is supported in the body and its band, so the summation by parts that makes it the impulse of
  ``-mu0 G phi`` never reaches a coarse-fine interface.

With one level and ``solver="uniform"`` the step performs the operations of the uniform-grid step
(``fluidcraft.ref.free_body.make_coupled_step`` wrapped by ``fluidcraft.ref.fringe.with_fringe``), which is
its check. ``solver="local"`` solves on level 0 alone with homogeneous Neumann conditions on its
boundary: the wrong coupling of a patch-local solve, kept as a measured comparison.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import nested, ops
from .bdim import immersion, kern0, mix, with_body
from .bdim import divergence_source
from .free_body import momentum_free
from .free_body import _WEAK, DeformingBody, InfluencePolicy, _matvec, _pin_weak_cells, _Shape, rigid_modes
from .fringe import Fringe, make_mask
from .poisson import dead_cells, solve_weighted_batched

SOLVERS = ("composite", "uniform", "local")


@dataclass(frozen=True)
class Follow:
    """The nest follows the body: ``anchor`` is the body centre in grid coordinates (those of the
    coarsest level's stored array) about which the boxes were laid out; the grid moves by one cell of
    the coarsest level whenever the centre is more than half such a cell from it, in the
    ``directions`` that follow."""

    anchor: tuple
    directions: tuple | None = None


# --------------------------------------------------------------------------- shifting the nest

def _strip_ranges(ext, n: int, c: int | None, d: int, sign: int, m: int) -> list:
    """Fine indices of the strip that a shift exposes: ``m`` layers along ``d`` at the leading side.

    ``c`` is the velocity component (its faces run ``0 .. 2 ext`` along ``c``), ``None`` for cells.
    """
    ranges = []
    for e in range(n):
        top = 2 * ext[e] + (1 if e == c else 0)
        if e == d:
            ranges.append(np.arange(0, m) if sign < 0 else np.arange(top - m, top))
        else:
            ranges.append(np.arange(0, top))
    return ranges


def _strip_velocity_stencil(nst: nested.NestedGrid, l: int, c: int, d: int, sign: int, m: int) -> dict:
    """Tensor-product quadratic interpolation of the exposed ``c``-faces of patch ``l`` from its parent.

    The formula of :func:`fluidcraft.ref.nested._velocity_stencil` (parent faces along ``c``, parent
    cell centres across it, the three nearest nodes per direction) for targets inside the patch.
    """
    fine, par = nst.grids[l], nst.grids[l + 1]
    n, lo, ext = fine.ndim, nst.lowers[l], nst.extents[l]
    gf, gp = fine.ghost, par.ghost
    mesh = [g.ravel() for g in np.meshgrid(*_strip_ranges(ext, n, c, d, sign, m), indexing="ij")]
    count = mesh[0].size
    nodes = [lo[e] + mesh[e] / 2.0 - (0.0 if e == c else 0.25) for e in range(n)]
    near = [np.floor(t + 0.5).astype(np.int64) for t in nodes]
    weights = [nested._quadratic(t - j) for t, j in zip(nodes, near)]
    idx_terms, w_terms = [], []
    for offsets in itertools.product((-1, 0, 1), repeat=n):
        index = [near[e] + offsets[e] + gp[e] for e in range(n)]
        w = np.ones(count)
        for e in range(n):
            w = w * weights[e][offsets[e] + 1]
        idx_terms.append(nested._flat(par.shape, index, par.periodic))
        w_terms.append(w)
    pos = nested._flat(fine.shape, [mesh[e] + gf[e] for e in range(n)], (False,) * n)
    return nested._pack(fine.shape, pos, None, (np.stack(idx_terms), np.stack(w_terms)))


def _strip_cells(nst: nested.NestedGrid, l: int, d: int, sign: int, m: int) -> np.ndarray:
    """Mask of the cells of patch ``l`` that a shift exposes."""
    grid = nst.grids[l]
    ranges = _strip_ranges(nst.extents[l], grid.ndim, None, d, sign, m)
    lo = tuple(g + int(r[0]) for g, r in zip(grid.ghost, ranges))
    hi = tuple(g + int(r[-1]) + 1 for g, r in zip(grid.ghost, ranges))
    return nested._box(grid.shape, lo, hi)


def make_shift(nst: nested.NestedGrid):
    """``shift(u, phi, d, sign) -> (u, phi)``: the composite state after the grid moved by one cell of
    the coarsest level along ``d`` (``sign = +1`` towards larger coordinates, ``-1`` towards smaller).

    The coarsest level must be periodic along ``d``. Its arrays are rolled by ``-sign`` (cell ``i``
    of the moved grid is cell ``i + sign`` of the old one). A patch of level ``l`` holds
    ``m = 2^(L-1-l)`` of its cells per coarsest cell: its arrays are rolled by ``-sign m``, and the
    ``m`` layers that appear at its leading side take the tensor-product quadratic interpolation of
    its parent (already shifted and filled) for the velocity and the linear one for the potential,
    which is only a warm start. Then the covered faces are averaged down. ``shift.cost`` lists per
    direction what one shift moves and interpolates.
    """
    L, n = nst.levels, nst.ndim
    top = nst.grids[-1]
    tables, cost = {}, {}
    for d in range(n):
        if not top.periodic[d]:
            continue
        for sign in (-1, 1):
            per_level = []
            faces = cells = 0
            for l in range(L - 1):
                m = 2 ** (L - 1 - l)
                if m >= 2 * nst.extents[l][d]:
                    raise ValueError(f"patch {l} is narrower than one cell of the coarsest level along {d}")
                st = [_strip_velocity_stencil(nst, l, c, d, sign, m) for c in range(n)]
                mask = _strip_cells(nst, l, d, sign, m)
                per_level.append((st, jnp.asarray(mask)))
                faces += sum(s["count"] for s in st)
                cells += int(mask.sum())
            tables[(d, sign)] = per_level
            if sign < 0:
                cost[d] = {"cells_relabelled_coarsest": int(np.prod(top.cells)),
                           "cells_copied_patches": int(sum(np.prod(g.cells) for g in nst.grids[:-1])),
                           "faces_interpolated": int(faces), "cells_interpolated": int(cells),
                           "layers_per_level": [2 ** (L - 1 - l) for l in range(L - 1)]}

    def shift(u, phi, d: int, sign: int):
        per_level = tables[(d, sign)]
        u, phi = list(u), list(nested.average_down_cells(nst, phi))
        u[-1] = tuple(jnp.roll(c, -sign, axis=d) for c in u[-1])
        phi[-1] = jnp.roll(phi[-1], -sign, axis=d)
        for l in range(L - 2, -1, -1):
            m = 2 ** (L - 1 - l)
            st, exposed = per_level[l]
            rolled = tuple(jnp.roll(c, -sign * m, axis=d) for c in u[l])
            u[l] = tuple(nested._fill(st[c], rolled[c], u[l + 1][c]) for c in range(n))
            phi[l] = jnp.where(exposed, nested.interpolate_cells(nst, l, phi[l + 1]),
                               jnp.roll(phi[l], -sign * m, axis=d))
        return nested.average_down(nst, u), phi

    shift.cost = cost
    shift.directions = tuple(d for d in range(n) if (d, 1) in tables)
    return shift


# --------------------------------------------------------------------------- the coupled step

class NestedBody:
    """Heun step for the composite field and one self-propelled deforming body on its finest level.

    ``state = (u, phi, xc, q, q_prev, orientation, t, k)``: ``u`` and ``phi`` are lists of levels
    (covered faces averaged down), ``xc`` the body centre in the lab frame, ``q`` the generalized
    velocity (``q_prev`` the one before), and ``k`` (int32, one entry per direction) the number of
    cells of the coarsest level the grid has moved: stored cell ``i`` of the coarsest level sits at
    ``(i + k) h`` in the lab frame. ``body.measure`` is built on ``nst.grids[0]`` and takes the
    centre in the coordinates of that level (interior corner at the origin).

    ``step(state, pre) -> (state, info)``; ``pre = prepare(weights)`` holds the V-cycles of the
    levels that do not carry the body and must be made inside the compiled function, outside its
    time loop, from ``weights = static_weights()`` passed in as an argument (:meth:`march`).

    * ``solver="composite"``: :class:`fluidcraft.ref.nested.CompositeProjection` (``method``, FAC-preconditioned);
      ``"uniform"`` (one periodic level only): the batched CG of the uniform-grid step, operation
      for operation; ``"local"``: level 0 alone with Neumann conditions on its boundary (a
      comparison, not a valid coupling).
    * ``fringe`` (:class:`fluidcraft.ref.fringe.Fringe`): the damping zone on the coarsest level,
      applied before the step at the offset from the body centre.
    * ``follow`` (:class:`Follow`): the nest follows the body by whole coarsest cells.
    * ``precond_dtype`` (e.g. ``jnp.float32``; composite solver only): the FAC V-cycle in that precision,
      as the single-precision V-cycles of the device (it is then rebuilt on every level in every stage).
    * ``outline(xl, orientation, t) -> (2, M)`` (optional): the body's outline in level-0
      coordinates, for the clearance diagnostic (smallest distance to each level's box).
    """

    def __init__(self, nst: nested.NestedGrid, nu: float, dt: float, body: DeformingBody, *,
                 eps_cells: float = 1.0, tol: float = 1e-10, maxiter: int | None = None, immerse=mix,
                 convection=None, fringe: Fringe | None = None,
                 follow: Follow | None = None, solver: str = "composite", method: str = "fgmres",
                 reflux: bool = False, sweeps: int = 2, outline=None, precond_dtype=None, fac_cycles: str = "post",
                 influence: InfluencePolicy | None = None):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        if not isinstance(body, DeformingBody):
            raise TypeError("NestedBody couples a DeformingBody")
        L, n = nst.levels, nst.ndim
        top, fine = nst.grids[-1], nst.grids[0]
        if solver == "uniform" and (L != 1 or not all(top.periodic)):
            raise ValueError("solver='uniform' is the single periodic level")
        if n == 2 and len(body.force) != 3:
            raise ValueError(f"2D deforming body needs 3 force components, got {len(body.force)}")
        if n == 3 and len(body.force) not in (0, 4, 6):   # 0: the body held in place (no rigid modes)
            raise ValueError(f"3D deforming body needs 0, 4 or 6 force components, got {len(body.force)}")
        self.nst, self.nu, self.dt, self.body = nst, nu, dt, body
        self.L, self.n = L, n
        self.h0, self.hb = fine.h, top.h
        self.vol = fine.h ** n
        self.eps = eps_cells * fine.h
        self.link_sweeps = 4 * int(math.ceil(eps_cells)) + 2
        self.tol = tol
        self.maxiter = (500 if solver != "composite" else 100) if maxiter is None else int(maxiter)
        self.immerse = immerse
        self.solver, self.method, self.sweeps = solver, method, sweeps
        self.precond_dtype = precond_dtype
        # patch V-cycles of a FAC application (nested.make_fac): "post" (one per level; the
        # composed time per pressure solve on the device is 15 to 30 percent lower); "both" is the other choice
        self.fac_cycles = fac_cycles
        # how stage 2 obtains the influence functions (free_body.InfluencePolicy; None: both stages solve them). Only
        # policies whose stage 1 solves in every step are served ("reuse": stage 2 takes the functions of stage 1
        # with ``cycles`` FAC corrections), so the state needs no stored functions.
        if influence is not None:
            if influence.stage1 != 1 or influence.stage2 not in (0, 1):
                raise ValueError("NestedBody serves influence policies with stage1 = 1 and stage2 in (0, 1)")
            if solver != "composite":
                raise ValueError("influence policies need the composite solver")
        self.influence = influence
        self.s = float(body.density_ratio)
        self.force = jnp.asarray(body.force)
        self.faces0 = [tuple(jnp.asarray(p) for p in fine.faces(d)) for d in range(n)]
        self.dtype = self.faces0[0][0].dtype
        self.period = tuple(length if p else None for length, p in zip(fine.lengths, fine.periodic))
        if not any(p is not None for p in self.period):
            self.period = None
        self.origin0 = tuple(float(o) for o in nst.origins[0])
        self.rhs, _, _ = nested.make_momentum(nst, nu, None, None, convection, reflux)
        self.carried = [tuple(jnp.asarray(nested.carried_faces(nst, l, d)) for d in range(n)) for l in range(L)]
        self.cell_weight = [float((g.h / fine.h) ** n) for g in nst.grids]
        self.momentum_sum = nested.make_momentum_sum(nst)
        # the damping zone, on the coarsest level
        self.fringe = fringe
        self.mask = None if fringe is None else make_mask(top, fringe, dt)
        # following
        self.follow = follow
        if follow is not None:
            dirs = (True,) * n if follow.directions is None else tuple(bool(v) for v in follow.directions)
            self.shift = make_shift(nst)
            self.follow_dirs = tuple(d for d in range(n) if dirs[d])
            for d in self.follow_dirs:
                if d not in self.shift.directions:
                    raise ValueError(f"the coarsest level is not periodic along {d}: the nest cannot follow there")
        else:
            self.shift, self.follow_dirs = None, ()
        self.outline = outline
        # boxes of every level in level-0 coordinates, for the clearance
        self.boxes = [(tuple(o - o0 for o, o0 in zip(nst.origins[l], self.origin0)),
                       tuple(o - o0 + c * nst.grids[l].h
                             for o, o0, c in zip(nst.origins[l], self.origin0, nst.grids[l].cells)))
                      for l in range(L)]
        if solver == "local":
            self.local_mu = tuple(jnp.asarray(fine.face_mask(d), dtype=self.dtype) for d in range(n))

    # ----------------------------------------------------------------------- setup helpers

    def static_weights(self) -> list:
        """Face weights of every level without a body, the argument of the compiled march."""
        return nested.poisson_weights(self.nst, dtype=self.dtype)

    def prepare(self, weights):
        """The V-cycles of the levels without the body, from traced ``weights`` (``None`` if there are none)."""
        if self.solver != "composite":
            return None
        # a preconditioner in another precision is rebuilt on every level in every stage (measurements only)
        pre = nested.prebuild(self.nst, weights, self.sweeps) if (self.L > 1 and self.precond_dtype is None) else None
        return {"weights": weights, "prebuilt": pre}

    def initial_state(self, xc0):
        u, phi = nested.zeros(self.nst, self.dtype)
        m = self.modes
        return (u, phi, tuple(jnp.asarray(c, dtype=self.dtype) for c in xc0), jnp.zeros(m, self.dtype),
                jnp.zeros(m, self.dtype), jnp.asarray(0.0, dtype=self.dtype), jnp.asarray(0.0, dtype=self.dtype),
                jnp.zeros(self.n, jnp.int32))

    @property
    def modes(self) -> int:
        return len(self.body.force)

    def local(self, xc, k):
        """The body centre in level-0 coordinates."""
        out = []
        for e in range(self.n):
            x = xc[e]
            if self.follow is not None:
                x = x - k[e].astype(self.dtype) * self.hb
            if self.origin0[e] != 0.0:
                x = x - self.origin0[e]
            out.append(x)
        return tuple(out)

    # ----------------------------------------------------------------------- geometry (level 0)

    def shape(self, xl, orientation, t) -> _Shape:
        """Geometry of the body at one pose on level 0 (``free_body._make_deforming_step.shape`` without walls)."""
        body, n, eps, h = self.body, self.n, self.eps, self.h0
        grid = self.nst.grids[0]
        smp = body.measure(xl, orientation, t)
        dist, normal = tuple(smp.dist), tuple(smp.normal)
        own = tuple(jnp.ones(grid.shape, self.dtype) for _ in range(n))
        own_c = jnp.ones(grid.shape, self.dtype)
        fluid_c = kern0(smp.dist_c / eps)
        rigid = rigid_modes(self.faces0, xl, self.period)
        if n == 3 and len(body.force) == 4:
            rigid = [*rigid[:3], rigid[5]]
        if len(body.force) == 0:
            rigid = []
        modes = [tuple(o * c for o, c in zip(own, m)) for m in rigid]
        mu0 = tuple(kern0(dd / eps) for dd in dist)
        if body.weak_link > 0.0:
            mu0 = _pin_weak_cells(mu0, fluid_c, body.weak_link, self.link_sweeps)
        weight = tuple(1.0 - m for m in mu0)
        udef = tuple(o * v for o, v in zip(own, smp.velocity))
        if modes:
            free, c, mass = momentum_free(udef, modes, weight, self.vol)
        else:   # held in place: the surface moves with u_def as it is
            free, c, mass = udef, jnp.zeros(0, self.dtype), jnp.zeros((0, 0), self.dtype)
        if body.sigma:
            sigma = own_c * divergence_source(udef, smp.dist_c, eps, h)
        else:
            sigma = jnp.zeros(grid.shape, self.dtype)
        return _Shape(dist, normal, mu0, fluid_c, own, own_c, rigid, modes, free, sigma, c, mass, smp.extent)

    def immersed(self, shp: _Shape, q):
        bvel = [sum(q[k] * shp.modes[k][d] for k in range(len(shp.modes))) + shp.udef[d] for d in range(self.n)]
        imm = immersion(shp.dist, shp.normal, tuple(bvel), self.eps, shp.sigma)
        if self.body.weak_link > 0.0:
            mu1n = tuple(tuple(jnp.where(m == 0.0, 0.0, c) for c in row) for m, row in zip(shp.mu0, imm.mu1n))
            imm = dataclasses.replace(imm, mu0=shp.mu0, mu1n=mu1n)
        return imm

    def impulse(self, imm, shp: _Shape, mixed, f, phi):
        """Generalized impulse the body gives the field, summed on level 0: mixing part plus pressure part."""
        h, vol = self.h0, self.vol
        if not shp.modes:
            return jnp.zeros(0, self.dtype)
        mix_part = jnp.stack([vol * sum(ops.fixed_sum(x * y) for x, y in zip(e, tuple(a - b for a, b in zip(mixed, f))))
                              for e in shp.modes])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(shp.own_c * phi * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h))
            for e in shp.rigid])
        return mix_part + pres_part

    # ----------------------------------------------------------------------- the solves of one stage

    def _composite(self, pre, mu0):
        weights = list(pre["weights"])
        weights[0] = tuple(a * m for a, m in zip(weights[0], mu0))
        return nested.CompositeProjection(self.nst, weights, self.tol, self.maxiter, self.sweeps, method=self.method,
                                prebuilt=pre["prebuilt"], precond_dtype=self.precond_dtype,
                                fac_cycles=self.fac_cycles)

    def _solve(self, pre, imm, shp, mixed, ws0, phi0, coef=1.0, store=None, solve_now: bool = True):
        """Pressure and influence functions of one stage.

        Returns ``(u, phi, responses, phis0, stats, rhs0_level0, live0)``: the projected field and its
        potential (lists of levels), per mode the field response ``w_k - mu G phi_k`` (list of
        levels), the level-0 potentials of all solves (leading axis), ``(iterations, residuals,
        imbalance)`` and the level-0 right-hand side of the pressure with its live cells.
        """
        nst, L, n, h = self.nst, self.L, self.n, self.h0
        if self.solver in ("uniform", "local"):
            mu = imm.mu0 if self.solver == "uniform" else tuple(a * m for a, m in zip(self.local_mu, imm.mu0))
            periodic = None if self.solver == "uniform" else (False,) * n
            live = jnp.logical_not(dead_cells(mu))
            if self.solver == "local":
                live = live & jnp.asarray(nst.grids[0].cell_mask())
            rhs0 = jnp.where(live, ops.divergence(mixed[0], h) - imm.sigma, 0.0)
            fluid = jnp.where(live, shp.fluid_c, 0.0)
            imbalance = ops.fixed_sum(rhs0)
            rhs0 = jnp.where(live, rhs0 - (imbalance / ops.fixed_sum(fluid)) * fluid, 0.0)
            rhs_all = jnp.stack([rhs0] + [jnp.where(live, ops.divergence(w, h), 0.0) for w in ws0])
            x0 = jnp.stack([phi0[0]] + [jnp.zeros_like(phi0[0]) for _ in ws0])
            if periodic is None:
                phis, iters, res = solve_weighted_batched(rhs_all, mu, h, x0=x0, tol=self.tol, maxiter=self.maxiter)
            else:
                phis, iters, res = solve_weighted_batched(rhs_all, mu, h, x0=x0, tol=self.tol, maxiter=self.maxiter,
                                                          periodic=periodic)
            phi = phis[0]
            u0 = tuple(a - m * b for a, m, b in zip(mixed[0], mu, ops.gradient(phi, h)))
            grads = [ops.gradient(phis[1 + k], h) for k in range(len(ws0))]
            resp = [[tuple(w[d] - mu[d] * gk[d] for d in range(n))] + [None] * (L - 1) for w, gk in zip(ws0, grads)]
            u = [u0] + list(mixed[1:])
            phi_levels = [phi] + list(phi0[1:])
            if L > 1:
                # the other levels are left as they are: only level 0 is meaningful with this solver
                zero = [tuple(jnp.zeros_like(c) for c in ul) for ul in mixed[1:]]
                resp = [[r[0]] + zero for r in resp]
            return u, phi_levels, resp, phis, (iters, res, imbalance * self.vol), rhs0, live
        comp = self._composite(pre, imm.mu0)
        live = comp.live
        zeros = [tuple(jnp.zeros_like(c) for c in ul) for ul in mixed]
        ws = [nested.average_down(nst, [w0] + zeros[1:]) for w0 in ws0]
        div = nested.divergence(nst, mixed)
        div[0] = div[0] - imm.sigma
        rhs0 = [jnp.where(live[l], div[l], 0.0) for l in range(L)]
        fluid = [jnp.where(live[0], shp.fluid_c, 0.0)] + [live[l].astype(self.dtype) for l in range(1, L)]

        def total(parts):
            out = ops.fixed_sum(parts[0])
            for l in range(1, L):
                out = out + self.cell_weight[l] * ops.fixed_sum(parts[l])
            return out

        imbalance = total(rhs0)
        share = imbalance / total(fluid)
        rhs0 = [jnp.where(live[l], rhs0[l] - share * fluid[l], 0.0) for l in range(L)]
        rhs_k = [[jnp.where(live[l], dv, 0.0) for l, dv in enumerate(nested.divergence(nst, w))] for w in ws]
        rhs_all = [jnp.stack([rhs0[l]] + [r[l] for r in rhs_k]) for l in range(L)]
        x0 = [jnp.stack([phi0[l]] + [jnp.zeros_like(phi0[l]) for _ in ws]) for l in range(L)]
        if solve_now:
            phis, iters, res = jax.vmap(comp.solve)(rhs_all, x0)
        else:
            # free_body._stage_solve on the composite grid: the pressure is solved; an influence function starts
            # from the stored one (per unit coefficient) and takes `cycles` corrections x <- x + FAC(b - L x);
            # its relative residual is reported in place of a solver's (one more operator)
            pol = self.influence
            p, it, rs = jax.vmap(comp.solve)([r[:1] for r in rhs_all], [x[:1] for x in x0])
            cols, rels = [], []
            for k in range(len(ws)):
                b = [rhs_all[l][1 + k] for l in range(L)]
                x = [coef * store[l][k] for l in range(L)] if pol.warm else [jnp.zeros_like(c) for c in b]
                for _ in range(pol.cycles):
                    r = [bl - al for bl, al in zip(b, comp.apply(list(x)))]
                    x = [xl + zl for xl, zl in zip(x, comp.precond(r))]
                if pol.report:
                    r = [bl - al for bl, al in zip(b, comp.apply(list(x)))]
                    bnorm = jnp.sqrt(comp.dot(b, b))
                    rels.append(jnp.sqrt(comp.dot(r, r)) / jnp.where(bnorm > 0.0, bnorm, 1.0))
                else:
                    rels.append(jnp.zeros((), rs.dtype))
                cols.append(x)
            phis = [jnp.concatenate([p[l], jnp.stack([c[l] for c in cols])]) for l in range(L)]
            iters = jnp.concatenate([it, jnp.zeros((len(ws),), dtype=it.dtype)])
            res = jnp.concatenate([rs, jnp.stack(rels)])

        def minus_flux(field, pot):
            flux = comp.flux(pot)
            out = [tuple(jnp.where(c, a - f, a) for c, a, f in zip(self.carried[l], field[l], flux[l]))
                   for l in range(L)]
            return nested.average_down(nst, out)

        phi = [phis[l][0] for l in range(L)]
        u = minus_flux(mixed, phi)
        resp = [minus_flux(ws[k], [phis[l][1 + k] for l in range(L)]) for k in range(len(ws))]
        return u, phi, resp, phis, (iters, res, imbalance * self.vol), rhs0[0], live[0]

    def stage(self, f_in, f_ref, base, coef, q_base, shp, v_star, q_n, mass_n, q_half, phi0, pre, store=None,
              solve_now: bool = True):
        """One coupled stage (``free_body._make_deforming_step.stage`` on a list of levels).

        Returns ``(u, phi, v, impulse, stats, jacobian)``; ``jacobian[j, k] = dQ_j / dv_k`` is the
        discrete mass of the body's region plus its added mass (per unit ``coef``). With an influence
        policy a seventh entry follows: the influence functions per unit ``coef`` (per level, leading
        axis the modes), which the next stage takes as ``store`` when it does not solve (``solve_now``).
        """
        L, n, h = self.L, self.n, self.h0
        imm = self.immersed(shp, v_star)
        g0 = self.immerse(f_in[0], imm, h)
        mixed = []
        for l in range(L):
            g = g0 if l == 0 else f_in[l]
            mixed.append(g if base is None else tuple(a + coef * b for a, b in zip(base[l], g)))
        mixed = nested.average_down(self.nst, mixed)
        zero = tuple(jnp.zeros_like(c) for c in f_in[0])
        ws0 = [tuple(coef * c for c in self.immerse(zero, with_body(imm, e), h)) for e in shp.modes]
        u, phi, resp, phis, (iters, res, imbalance), rhs0, live = self._solve(pre, imm, shp, mixed, ws0, phi0,
                                                                             coef, store, solve_now)
        if not ws0:   # held in place: no rigid velocity to solve for (the diagnostics as at the end)
            strength = None
            for d in range(n):
                mm = jnp.maximum(imm.mu0[d], jnp.roll(imm.mu0[d], -1, axis=d))
                strength = mm if strength is None else jnp.maximum(strength, mm)
            weakest = jnp.min(jnp.where(live, strength, jnp.inf))
            weak_rhs = jnp.max(jnp.where(live & (strength < _WEAK), jnp.abs(rhs0), 0.0))
            none = jnp.zeros(0, self.dtype)
            return u, phi, v_star, none, (iters, res, imbalance, weakest, weak_rhs), jnp.zeros((0, 0), self.dtype)
        phis0 = phis[0] if isinstance(phis, list) else phis
        imp = self.impulse(imm, shp, mixed[0], f_ref[0], phis0[0])
        d_imp = jnp.stack([
            self.impulse(imm, shp, tuple(a + b for a, b in zip(f_ref[0], w)), f_ref[0], phis0[1 + k])
            for k, w in enumerate(ws0)], axis=1)
        q_end = q_base + coef * v_star
        residual = ((self.s - 1.0) * (_matvec(shp.mass, q_end) - _matvec(mass_n, q_n)) / self.dt
                    + (q_half + imp) / self.dt - self.force)
        jac = coef * (self.s - 1.0) * shp.mass / self.dt + d_imp / self.dt
        dv = jnp.linalg.solve(jac, -residual)
        m = len(ws0)
        u = [tuple(ud + sum(dv[k] * resp[k][l][d] for k in range(m)) for d, ud in enumerate(u[l]))
             for l in range(L)]
        if isinstance(phis, list):
            phi = [phi[l] + sum(dv[k] * phis[l][1 + k] for k in range(m)) for l in range(L)]
        else:
            phi = [phi[0] + sum(dv[k] * phis[1 + k] for k in range(m))] + list(phi[1:])
        strength = None
        for d in range(n):
            mm = jnp.maximum(imm.mu0[d], jnp.roll(imm.mu0[d], -1, axis=d))
            strength = mm if strength is None else jnp.maximum(strength, mm)
        weakest = jnp.min(jnp.where(live, strength, jnp.inf))
        weak_rhs = jnp.max(jnp.where(live & (strength < _WEAK), jnp.abs(rhs0), 0.0))
        out = (u, phi, v_star + dv, imp + _matvec(d_imp, dv), (iters, res, imbalance, weakest, weak_rhs),
               d_imp / coef)
        if self.influence is not None:
            out = out + ([p[1:] / coef for p in phis],)
        return out

    # ----------------------------------------------------------------------- following and the zone

    def _follow(self, u, phi, xc, k):
        shifts = []
        for d in range(self.n):
            if d not in self.follow_dirs:
                shifts.append(jnp.zeros((), jnp.int32))
                continue
            dev = xc[d] - k[d].astype(self.dtype) * self.hb - self.follow.anchor[d]
            s = jnp.where(dev < -0.5 * self.hb, -1, jnp.where(dev > 0.5 * self.hb, 1, 0)).astype(jnp.int32)
            u, phi = jax.lax.switch(s + 1, [lambda a, d=d: self.shift(a[0], a[1], d, -1),
                                            lambda a: (list(a[0]), list(a[1])),
                                            lambda a, d=d: self.shift(a[0], a[1], d, 1)], (u, phi))
            shifts.append(s)
        return u, phi, k + jnp.stack(shifts)

    def clearance(self, xl, orientation, t):
        """Smallest distance of the outline from the boundary of each level's box (coarsest: +inf if periodic)."""
        poly = self.outline(xl, orientation, t)
        out = []
        for l in range(self.L):
            lo, hi = self.boxes[l]
            best = jnp.asarray(jnp.inf, dtype=self.dtype)
            for e in range(self.n):
                if l == self.L - 1 and self.nst.grids[-1].periodic[e]:
                    continue
                best = jnp.minimum(best, jnp.minimum(jnp.min(poly[e]) - lo[e], hi[e] - jnp.max(poly[e])))
            out.append(best)
        return jnp.stack(out)

    # ----------------------------------------------------------------------- the step

    def step(self, state, pre=None):
        u, phi, xc, q, q_prev, orientation, t, k = state
        n, dt, L = self.n, self.dt, self.L
        u, phi = list(u), list(phi)
        if self.follow is not None:
            u, phi, k = self._follow(u, phi, xc, k)
        if self.mask is not None:
            centre = xc if self.follow is None else tuple(xc[e] - k[e].astype(self.dtype) * self.hb for e in range(n))
            u[-1] = tuple(a * b for a, b in zip(u[-1], self.mask(centre)))
        zq = jnp.zeros_like(q)
        xl0 = self.local(xc, k)
        shp0 = self.shape(xl0, orientation, t)
        r0 = self.rhs(u)
        f1 = [tuple(a + dt * b for a, b in zip(u[l], r0[l])) for l in range(L)]
        inf = self.influence
        v1_star = 2.0 * q - q_prev if inf is not None and inf.predict else q   # free_body.InfluencePolicy.predict
        out1 = self.stage(f1, f1, None, 1.0, zq, shp0, v1_star, q, shp0.mass, zq, phi, pre)
        u1, phi1, q1, imp1, st1, jac1 = out1[:6]
        free = q.shape[0] > 0   # no rigid modes: the body is held in place
        frame0 = q - shp0.correction
        xc1 = tuple(c + dt * frame0[e] for e, c in enumerate(xc)) if free else xc
        orientation1 = self.body.advance(orientation, frame0[n:], dt) if free else orientation
        t1 = t + dt
        shp1 = self.shape(self.local(xc1, k), orientation1, t1)
        r1 = self.rhs(u1)
        w = [tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u[l], u1[l], r1[l])) for l in range(L)]
        f_in = [tuple(a + dt * c for a, c in zip(u[l], r1[l])) for l in range(L)]
        base, coef, q_base = [tuple(0.5 * a for a in u1[l]) for l in range(L)], 0.5, 0.5 * q1
        v2_star = 2.0 * q1 - q
        if inf is None:
            out2 = self.stage(f_in, w, base, coef, q_base, shp1, v2_star, q, shp0.mass,
                              0.5 * imp1, [0.5 * p for p in phi1], pre)
        else:
            out2 = self.stage(f_in, w, base, coef, q_base, shp1, v2_star, q, shp0.mass,
                              0.5 * imp1, [0.5 * p for p in phi1], pre, store=out1[6], solve_now=inf.stage2 == 1)
        u2, phi2, v2, imp2, st2, jac2 = out2[:6]
        q2 = q_base + coef * v2
        frame = 0.5 * (frame0 + q2 - shp1.correction)
        xc_next = tuple(c + dt * frame[e] for e, c in enumerate(xc)) if free else xc
        orientation_next = self.body.advance(orientation, frame[n:], dt) if free else orientation
        new = (u2, [2.0 * p for p in phi2], xc_next, q2, q, orientation_next, t1, k)
        if L == 1:
            momentum = jnp.stack([self.vol * ops.fixed_sum(c) for c in u2[0]])
        else:
            momentum = self.momentum_sum(u2)
        umax = jnp.asarray(0.0, dtype=self.dtype)
        for l in range(L):
            for c, m in zip(u2[l], self.carried[l]):
                umax = jnp.maximum(umax, jnp.max(jnp.where(m, jnp.abs(c), 0.0)))
        info = {"cg_iterations": jnp.stack([st1[0], st2[0]]), "cg_residual": jnp.stack([st1[1], st2[1]]),
                "net_source": jnp.stack([st1[2], st2[2]]), "weakest_cell": jnp.stack([st1[3], st2[3]]),
                "weak_rhs": jnp.stack([st1[4], st2[4]]),
                "correction": jnp.stack([shp0.correction, shp1.correction]), "frame_velocity": frame,
                "extent": jnp.maximum(shp0.extent, shp1.extent), "momentum": momentum, "umax": umax,
                "jacobian": jac1, "mass": shp0.mass, "shift": k - state[7]}
        if self.outline is not None:
            info["clearance"] = self.clearance(xl0, orientation, t)
        return new, info

    def march(self, nsteps: int, record):
        """``run(state, weights) -> (state, histories)``: ``nsteps`` steps, ``record(state, info)`` kept per step."""

        def run(state, weights):
            pre = self.prepare(weights)

            def body_fn(carry, _):
                carry, info = self.step(carry, pre)
                return carry, record(carry, info)

            return jax.lax.scan(body_fn, state, None, length=nsteps)

        return run

    def divergence_spread(self, state):
        """Largest minus smallest composite divergence over the fluid cells at least three band half-widths
        from the body.

        The projection leaves the uniform source that makes the periodic problem compatible (the body's
        change of area, spread over the fluid), so the divergence of the fluid is a constant plus the
        residual of the composite solves; the spread is that residual. The last projection of a step
        was made at the predicted pose of its end, which differs from the pose the step ends at by a
        fraction of a cell, so the band (where the target is ``sigma``) is left out.
        """
        u, _, xc, _, _, orientation, t, k = state
        smp = self.body.measure(self.local(xc, k), orientation, t)
        div = nested.divergence(self.nst, u)
        hi = jnp.asarray(-jnp.inf, dtype=self.dtype)
        lo = jnp.asarray(jnp.inf, dtype=self.dtype)
        for l in range(self.L):
            keep = jnp.asarray(nested.valid_cells(self.nst, l))
            if l == 0:
                keep = keep & (smp.dist_c > 3.0 * self.eps)
            hi = jnp.maximum(hi, jnp.max(jnp.where(keep, div[l], -jnp.inf)))
            lo = jnp.minimum(lo, jnp.min(jnp.where(keep, div[l], jnp.inf)))
        return hi - lo
