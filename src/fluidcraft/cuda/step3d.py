"""Python side of the 3D step's flow in CUDA (``cuda/step3d``, extension ``_fluidcraft_step3d``).

The step of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`
without a body, on a :class:`fluidcraft.ref.grid.Grid` with bounded directions, with the state on the GPU and
one CUDA graph per step. The conditions are the reference's :class:`fluidcraft.ref.boundary.Side` objects
(wall, slip, inflow with a value or profiles, outflow with a convection speed); their values are
evaluated here once by the reference (``boundary._side_velocity``) and uploaded as planes. A
time-dependent inflow (``inflow_factor``, the reference's ``g(t)``) is tabulated for a fixed step:
row ``n`` holds ``g(n dt)`` and ``g(n dt + dt)``, the factors the reference step takes at
``t = n dt``.

The Poisson weights are the reference's :func:`fluidcraft.ref.boundary.poisson_weights` without a body (the
grid's face weights), the hierarchy :func:`fluidcraft.cuda.poisson3d.hierarchy3d` with the grid's periodic
flags. The device keeps ``x2 = phi2``; the reference step returns ``phi = 2 phi2``.

Device differences from the reference that do not reach the state (written here so that comparisons
know them): the state is filled in place at the start of the step (the reference fills a copy; ``fill``
is idempotent, so a filled state is unchanged), u1 is filled in place before the second right-hand side
(the reference averages the unfilled u1; the two differ only on the first ghost layer of the tangential
components, which the final fill of u2 overwrites), and the second-stage average is filled after it is
formed (the reference averages u1 with the filled candidate; same values on every face but the
tangential ghost layers).
"""

from __future__ import annotations

import functools
import importlib
import logging

import jax
import numpy as np

from .. import capacity
from .. import _backend
from ..ref import boundary as bd
from ..ref.grid import Grid
from ..ref.poisson import live_regions
from . import poisson3d as p3
from .cg_guard import CGStagnation, CGWatch  # noqa: F401  (CGStagnation re-exported)
from .cg_guard import cg_mode as cg_mode_of
from .schemes import STEP3D_SCHEMES, scheme_code

KIND = {"wall": 0, "slip": 1, "inflow": 2, "outflow": 3}
# M-L0: a solve with the float32 V-cycle that has not converged after this many CG
# iterations makes its step stall; the step is then done again in float64.
STALL_ITERS = 100
_log = logging.getLogger("fluidcraft.fallback")
STENCIL = p3.STENCIL


@functools.cache
def extension():
    """The module ``_fluidcraft_step3d``, or ``None`` when it is not built."""
    if _backend.reference_forced():
        return None
    try:
        return importlib.import_module("_fluidcraft_step3d")
    except ImportError:
        return None


def available() -> bool:
    if extension() is None:
        return False
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def unavailable_reason() -> str:
    if _backend.reference_forced():
        return _backend.REASON
    if extension() is None:
        return "the CUDA extension _fluidcraft_step3d is not built (cmake -S cuda -B build)"
    return "no CUDA device"


def band_of(imm, shape):
    """Faces where :func:`fluidcraft.ref.bdim.mix` is not the identity: index, component, mu0, mu1 n, body."""
    idx, comp, mu0, mu1n, body = [], [], [], [], []
    for d in range(3):
        m0 = np.asarray(imm.mu0[d], dtype=np.float64)
        m1 = [np.asarray(imm.mu1n[d][e], dtype=np.float64) for e in range(3)]
        b = np.asarray(imm.body[d], dtype=np.float64)
        sel = (m0 != 1.0) | (m1[0] != 0.0) | (m1[1] != 0.0) | (m1[2] != 0.0)
        flat = np.nonzero(sel.ravel())[0]
        idx.append(flat.astype(np.int32))
        comp.append(np.full(flat.size, d, dtype=np.uint8))
        mu0.append(m0.ravel()[flat])
        mu1n.append(np.stack([c.ravel()[flat] for c in m1], axis=1))
        body.append(b.ravel()[flat])
    return {"idx": np.concatenate(idx), "comp": np.concatenate(comp), "mu0": np.concatenate(mu0),
            "mu1n": np.ascontiguousarray(np.concatenate(mu1n, axis=0)), "body": np.concatenate(body)}


def band_by_chunk(band: dict, shape, lz: int, chunks: int | None = None):
    """The band reordered by the axis-0 chunk of its faces (stable: the original order within a chunk) and the offsets
    of the chunks (FlowConfig::force_slab, MG3d2). ``band`` holds local indices in arrays of ``shape``; ``chunks``: the
    chunks counted (default all of the axis)."""
    plane = int(shape[1]) * int(shape[2])
    ch = (band["idx"].astype(np.int64) // plane) // int(lz)
    order = np.argsort(ch, kind="stable")
    out = {k: np.ascontiguousarray(v[order]) for k, v in band.items()}
    n = int(shape[0]) // int(lz) if chunks is None else int(chunks)
    off = np.searchsorted(ch[order], np.arange(n + 1)).astype(np.int32)
    return out, np.ascontiguousarray(off)


def side_planes(grid: Grid, side, d: int, s: int):
    """The three component planes of a side's values over the two other axes (ascending): ``(K, n_p, n_q)``
    arrays (K = 1 for a plain value), or None for components without a value (zero)."""
    out = []
    for e in range(3):
        if side.velocity is None or side.kind not in ("wall", "inflow"):
            out.append(None)
            continue
        v = np.asarray(bd._side_velocity(grid, side, d, s, e), dtype=np.float64)
        prof = isinstance(side.velocity, tuple)
        if not prof:
            v = v[None]
        # the value does not depend on the index along d: take the plane at the boundary face
        plane = np.take(v, grid.boundary_index(d, s), axis=d + 1)
        out.append(np.ascontiguousarray(plane))
    return out


def inflow_rows(g, k: int, cap: int) -> np.ndarray:
    """The factor table of an inflow control (:mod:`fluidcraft.ref.control`): every one of the ``cap`` rows holds the
    factors at the start and at the end of a step, ``[2][k]``. ``g`` is a scalar or ``(k,)`` (held over the step)
    or ``(2,)`` / ``(2, k)`` (start, end), as the reference's ``control={"inflow": ...}``."""
    a = np.asarray(g, dtype=np.float64)
    if a.shape == (2,) and k == 2:
        raise ValueError("inflow control with two profiles: (2,) is ambiguous; give (2, 2) as (start, end) per profile")
    if a.shape == ():
        pair = np.full((2, k), float(a))
    elif a.shape == (k,) and k > 1:
        pair = np.stack([a, a])                         # one factor per profile, held over the step
    elif a.shape == (2,):
        pair = np.repeat(a.reshape(2, 1), k, axis=1)    # (start, end), the same for every profile
    elif a.shape == (2, k):
        pair = a
    else:
        raise ValueError(f"inflow control: a scalar, ({k},) per profile, (2,) as (start, end), or (2, {k}); got {a.shape}")
    return np.ascontiguousarray(np.broadcast_to(pair, (int(cap), 2, k)))


class Flow3D:
    """The bounded flow on the GPU (C2; with a fixed body ``imm``, C3).

    ``grid``: a 3D :class:`fluidcraft.ref.grid.Grid` (stored axes 1 and 2 multiples of 32, axis 0 halvable);
    ``bc``: per direction ``None`` (periodic) or ``(lower, upper)`` :class:`fluidcraft.ref.boundary.Side`;
    ``dt``: the fixed step; ``convection``: as :func:`fluidcraft.ref.boundary.convection_for` (a name or None);
    ``inflow_factor``: ``g(t)`` (scalar, or one value per profile) with ``factor_steps`` rows tabulated;
    ``outflow``: "all", "live" or "weighted" (the shift in proportion to the faces' mu0; T-O1); ``prescribed``: "kept" (with a
    body the mixed candidate is filled again, so the prescribed
    boundary faces keep their values; the device has only this one);
    ``warm``: the CG warm start ("reference" or "extrapolate").
    ``imm``: a :class:`fluidcraft.ref.bdim.Immersion` of a fixed body on the stored grid (``sigma = 0``), or None:
    the Poisson weights are then ``boundary.poisson_weights(imm, grid)`` and the band of
    :func:`band_of` is mixed after the fill, as the reference's ``immersed``.
    ``force`` (C4): None, a constant acceleration ``(a0, a1, a2)``, or "fields" (face fields written on the device by
    a module, the temperature's buoyancy; the reference's ``force=(a0, a1)``: added to R(u) and R(u1) on the advanced
    faces).
    ``policy``: "fixed" (``dt``) or "adaptive" (WaterLily's rule over the interior cells with ``coef``; ``dt``
    is then ignored). ``factor_table``: ``(knots,
    values)`` of a piecewise-linear inflow factor (values ``(n,)`` or ``(n, K)`` for K profiles) evaluated on
    the device each step as ``numpy.interp`` (C4), in place of ``inflow_factor``.
    ``forces`` (C3b, with ``imm``): ``(own, box, weights)`` of a momentum exchange as
    :func:`fluidcraft.cases.flows.schaefer_turek_3d_1z.make_force`: the body's own faces (three face masks), the box of cells (three slices)
    and the pressure weights on it (three arrays of the box's shape); :meth:`force_history` returns the sums.
    ``compatible``: the pressure CG projects the constant on the live cells out of the residual and of the
    preconditioned residual at every iteration and at the start, as the reference's ``compatible=True``
    (:func:`fluidcraft.ref.poisson.solve_weighted`, the bounded step's option); needs the float64 cycle.
    ``coarse``: "blocks" (default) stores the coarse levels of a whole-level hierarchy
    (any bounded direction) by blocks of 2 x 4 x 8 cells, the blocks equal to the level's most frequent stencil not at
    all (poisson3d ``Config::ctiled``); ``coarse_dedup`` (default True) stores equal blocks once. Every cell reads the
    same numbers as from the whole level, so the results do not change; "whole" is the earlier storage.
    ``prepare`` (default True): records the step at the end of the constructor; False leaves it to :meth:`prepare`,
    so that a module can join the recipe first (the coupled temperature, :class:`fluidcraft.cuda.heat3d.Heat3D`).
    ``module_solve`` (K-IB2): a module joined before :meth:`prepare` owns every stage's
    pressure solve (the flow keeps the CG start and records no CG).
    ``tail``: the dense matrix of the V-cycle from this coarse level down (poisson3d's tail; "auto": the level of
    :func:`fluidcraft.cuda.poisson3d.default_tail_level`, None, the default: none), for the whole-grid periodic
    hierarchy (the coarse levels stored whole). ``regions``: "auto" (default) finds the connected regions of the live cells of a
    fixed body (:func:`fluidcraft.ref.poisson.live_regions`) when the flow has an outflow side corrected over the live
    faces (``outflow`` "live" or "weighted"); with more than one region (parallel channels between fins) the outflow
    correction balances every region on its own, the reference's ``regions`` of
    :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`, because the Neumann problem needs a right-hand side that
    sums to zero over every region. With at most one region at the sides of the domain (one region, or one region
    and pockets inside a body, which have no flux to balance) nothing changes, launch for launch. ``None``: the
    single correction whatever the regions; ``(labels, count)``: the regions as given. :attr:`regions` holds
    ``(labels, count)`` when several regions are balanced, else None.
    """

    def __init__(self, grid: Grid, nu: float, dt: float, bc, *, convection=None, tol: float = 1e-10,
                 maxiter: int = 500, mg_dtype="auto", inflow_factor=None, factor_steps: int = 0,
                 outflow: str = "all", warm: str = "reference", buffers: str = "production", host: bool = False,
                 lz: int = 0, plz: int = 0, hist_cap: int = 65536, imm=None, prescribed: str = "kept",
                 force=None, policy: str = "fixed", coef: float = 1.0, factor_table=None, forces=None,
                 compatible: bool = False, prepare: bool = True, fuse: bool = False, side_slab: bool = False,
                 coarse: str = "blocks", coarse_dedup: bool = True,
                 stall_iters: int = STALL_ITERS, cg_mode=None, module_solve: bool = False, regions="auto",
                 tail=None, _hier=None, _cg=None):
        ctor = {k: v for k, v in locals().items() if k not in ("self", "grid", "nu", "dt", "bc", "_hier")}
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        if grid.ndim != 3:
            raise ValueError("the 3D step is 3D")
        if outflow not in bd.OUTFLOW_MODES:
            raise ValueError(f"outflow must be one of {bd.OUTFLOW_MODES}")
        if prescribed != "kept" and imm is not None:
            raise NotImplementedError("the device keeps the prescribed faces (prescribed='kept')")
        bc = bd._check(grid, bc)
        self.grid, self.bc = grid, bc
        self.shape = tuple(grid.shape)
        # the CG tolerance mode: "verify" or "compute" sets tol and the layer-2
        # acceptance factor; None keeps tol as given (acceptance 100 tol), as before
        self._cgm = None if cg_mode is None else cg_mode_of(cg_mode)
        if self._cgm is not None:
            tol = self._cgm["tol"]
        self.cg_mode = "explicit" if self._cgm is None else self._cgm["mode"]
        self.h, self.nu, self.dt, self.tol = float(grid.h), float(nu), float(dt), float(tol)
        # mg_dtype "auto" (the default since M-L0): the float32 V-cycle with at most
        # stall_iters CG iterations per solve; a step in which a solve stalls is done again from the same state by a
        # float64 twin (built at the first stall) and recorded in `fallbacks`. Without the plainly recorded step (a
        # module joins the recipe: prepare=False; staged buffers; host-driven; compatible; body force fields set by
        # the caller) "auto" is the float64 V-cycle, as before.
        self.auto = isinstance(mg_dtype, str)
        if self.auto and mg_dtype != "auto":
            raise ValueError(f"mg_dtype: a numpy float type or 'auto', got {mg_dtype!r}")
        if self.auto and (not prepare or buffers != "production" or host or compatible or isinstance(force, str)):
            self.auto, mg_dtype = False, np.float64
        if self.auto:
            mg_dtype, maxiter = np.float32, min(int(maxiter), int(stall_iters))
        self.mg_mode = "auto" if self.auto else np.dtype(mg_dtype).name
        self.stall_iters = int(stall_iters)
        self._ctor, self._twin, self.fallbacks = ctor, None, []
        self.dtype = np.dtype(mg_dtype)
        if imm is None:
            mu = tuple(np.ascontiguousarray(w) for w in grid.face_weights())
        else:
            if float(np.max(np.abs(np.asarray(imm.sigma)))) != 0.0:
                raise NotImplementedError("sigma != 0 (deforming bodies) is not supported")
            mu = tuple(np.ascontiguousarray(np.asarray(m, dtype=np.float64)) for m in bd.poisson_weights(imm, grid))
        self.mu, self.imm = mu, imm
        self.hier = p3.hierarchy3d(mu, self.h, "window", grid.periodic) if _hier is None else _hier
        shapes, flags = self.hier["shapes"], self.hier["flags"]
        nlev = len(shapes)
        if tail == "auto":
            tail = p3.default_tail_level(self.hier)
        self.tail_level = None if tail is None else int(tail)
        pcfg = {"n": list(self.shape), "h": self.h, "levels": nlev, "lshape": [list(s) for s in shapes],
                "coarsen": [[int(f) for f in fl] for fl in flags],
                "wstart": [[0, 0, 0]] + [[int(v) for v in self.hier["coarse"][k]["start"]] for k in range(1, nlev)],
                "wwidth": [[0, 0, 0]] + [[int(v) for v in self.hier["coarse"][k]["win"].shape[3:]]
                                         for k in range(1, nlev)],
                "mg_f32": int(self.dtype == np.float32), "tol": self.tol, "maxiter": int(maxiter),
                "tail_level": -1 if self.tail_level is None else self.tail_level, "lz": int(plz),
                "periodic": [int(p) for p in grid.periodic]}
        if compatible:
            if self.dtype != np.float64:
                raise ValueError("compatible needs the float64 cycle (mg_dtype=np.float64)")
            pcfg["compatible"] = 1
        if _cg is not None:  # M-CG, tests only: (stag_k, accept) of the float64 cycle's guard (defaults 20, 100)
            pcfg["stag_k"], pcfg["accept"] = int(_cg[0]), float(_cg[1])
        elif self._cgm is not None:
            pcfg["accept"] = float(self._cgm["accept"])
        self.cg_accept = float(pcfg.get("accept", 100.0))
        # coarse levels of a whole-level hierarchy (a bounded direction) stored by blocks (poisson3d Config::ctiled): the
        # uniform blocks read the level's most frequent stencil, the same numbers
        if coarse not in ("blocks", "whole"):
            raise ValueError(f"coarse must be 'blocks' or 'whole', got {coarse!r}")
        store = [None] * nlev
        if coarse == "blocks" and self.hier["mode"] == "full":
            for k in range(1, nlev - 1):
                store[k] = p3.block_store(self.hier["coarse"][k], self.dtype, dedup=bool(coarse_dedup))
        if any(st is not None for st in store):
            if self.tail_level is not None:
                raise NotImplementedError("tail with coarse levels stored by blocks: give coarse='whole'")
            pcfg["ctiled"] = 1
            pcfg["ctile"] = [-1 if st is None else int(st["slots"]) for st in store]
        self.store = store
        kinds = [[-1, -1] for _ in range(3)]
        speeds = [[0.0, 0.0] for _ in range(3)]
        backflow = [[0, 0] for _ in range(3)]
        profiles = [[0, 0] for _ in range(3)]
        nprof = 0
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                kinds[d][s] = KIND[side.kind]
                speeds[d][s] = float(side.speed or 0.0)
                backflow[d][s] = int(bool(getattr(side, "backflow", False)))
                if side.kind == "inflow" and isinstance(side.velocity, tuple):
                    profiles[d][s] = len(side.velocity)
                    nprof = len(side.velocity)
        factor, kf = 0, 1
        if factor_table is not None:
            if inflow_factor is not None:
                raise ValueError("give inflow_factor or factor_table, not both")
            knots = np.ascontiguousarray(np.asarray(factor_table[0], dtype=np.float64))
            values = np.asarray(factor_table[1], dtype=np.float64)
            values = np.ascontiguousarray(values.reshape(values.shape[0], -1))
            factor, kf = 3, values.shape[1]
            if nprof and nprof != kf:
                raise ValueError("factor_table needs one column per profile")
        elif inflow_factor is not None:
            factor, kf = (2, nprof) if nprof else (1, 1)
            if factor_steps < 1:
                raise ValueError("a time-dependent inflow needs factor_steps >= 1")
        elif nprof and factor_table is None:
            raise ValueError("inflow sides given by profiles need inflow_factor")
        self._inflow = (factor, kf, int(factor_steps))
        live = ~np.asarray(bd.dead_cells(tuple(jax.numpy.asarray(m) for m in mu)))
        count = 0
        outw = {}
        outw_faces = {(d, s) for d, s, _, _ in bd.outflow_faces(grid, bc)}
        mu0 = None if imm is None else [np.asarray(m, dtype=np.float64) for m in imm.mu0]
        for d, s, mask, _ in bd.outflow_faces(grid, bc):
            m = mask & np.asarray(bd.inner_live(live, d, s)) if outflow in ("live", "weighted") else mask
            if outflow == "weighted":
                w = np.ones(grid.shape) if mu0 is None else mu0[d]
                count += float(np.sum(np.where(m, w, 0.0)))
                outw[(d, s)] = np.ascontiguousarray(np.take(w, grid.boundary_index(d, s), axis=d))
            else:
                count += int(np.sum(m))
        # several regions of live cells that are not connected: every region balanced on its own
        self.regions, outr = None, {}
        if isinstance(regions, str) and regions != "auto":
            raise ValueError(f"regions: 'auto', None or (labels, count), got {regions!r}")
        if regions is not None and imm is not None and outw_faces and outflow in ("live", "weighted"):
            labels, nreg = live_regions(mu) if isinstance(regions, str) else (np.asarray(regions[0]), int(regions[1]))
            if labels.shape != self.shape:
                raise ValueError("regions: the labels do not have the grid's shape")
            total, open_regions, fed = np.zeros(nreg), set(), set()
            for d, s, mask in bd.boundary_faces(grid):
                inner = labels if s == 0 else np.roll(labels, 1, axis=d)
                plane = np.take(np.where(mask, inner, 0), grid.boundary_index(d, s), axis=d)
                outr[(d, s)] = np.ascontiguousarray(plane.astype(np.int32))
                here = {int(k) for k in np.unique(plane) if k > 0}
                open_regions |= here
                if bc[d][s].kind == "inflow":
                    fed |= here
                if (d, s) in outw_faces:  # an outflow side: the weights of its faces, summed per region
                    w = outw.get((d, s))
                    w = np.ones(plane.shape) if w is None else w
                    for k in here:
                        total[k - 1] += float(np.sum(np.where(plane == k, w, 0.0)))
            # regions that reach no side of the domain (a pocket inside a body) have no flux to balance: with at
            # most one region at the sides the single correction is the per-region one, and the launches stay
            if len(open_regions) > 1:
                if compatible:
                    raise NotImplementedError("several regions with compatible=True: the device's CG projects one "
                                              "constant, not one per region (the reference does)")
                self.regions = (labels, nreg)
                self._outr_total = np.ascontiguousarray(self.h * self.h * total)
                closed = sorted(k for k in fed if not total[k - 1] > 0.0)
                if closed:
                    _log.warning("Flow3D: region(s) %s of the live cells have an inflow side and no outflow face; "
                                 "their pressure problem has no solution unless the inflow sums to zero", closed)
        if policy not in ("fixed", "adaptive"):
            raise ValueError(f"unknown policy {policy!r}")
        cfg = {"n": list(self.shape), "h": self.h, "nu": self.nu, "policy": 0 if policy == "fixed" else 1,
               "coef": float(coef), "dt": self.dt if policy == "fixed" else 0.0,
               "scheme": scheme_code(convection, STEP3D_SCHEMES), "tol": self.tol, "lz": int(lz),
               "hist_cap": int(hist_cap),
               "warm": {"reference": 0, "extrapolate": 1}[warm],
               "buffers": {"production": 0, "staged": 1}[buffers], "host": int(bool(host)),
               "module_solve": int(bool(module_solve)),
               "periodic": [int(p) for p in grid.periodic], "ghost": [int(g) for g in grid.ghost],
               "side_kind": kinds, "side_speed": speeds, "side_backflow": backflow, "side_profiles": profiles,
               "factor": factor, "factor_k": kf, "factor_cap": int(factor_steps) if factor in (1, 2) else 0,
               "factor_nk": int(len(factor_table[0])) if factor == 3 else 0,
               "outflow_live": {"all": 0, "live": 1, "weighted": 2}[outflow],
               "outflow_area": self.h * self.h * count,
               "force": 0 if force is None else (2 if isinstance(force, str) else 1),
               "force_c": [0.0, 0.0, 0.0] if force is None or isinstance(force, str) else [float(a) for a in force],
               "poisson": pcfg}
        if self.regions is not None:  # FlowConfig::outflow_regions; absent: as before
            cfg["outflow_regions"] = int(self.regions[1])
        if fuse:  # the predictor and the CG start in one kernel (no body; FlowConfig::fuse); absent: as before
            cfg["fuse"] = 1
        if side_slab:  # the outflow sums by axis-0 chunks (FlowConfig::side_slab, MG3c); absent: as before
            cfg["side_slab"] = 1
        band, body_field = None, 0
        if imm is not None:
            band = band_of(imm, self.shape)
            body_field = int(any(float(np.max(np.abs(np.asarray(b)))) != 0.0 for b in imm.body))
            cfg.update({"body": 1, "band_count": int(band["idx"].size), "body_field": body_field})
        if forces is not None:
            if imm is None:
                raise ValueError("forces need a body (imm)")
            own_faces, box, fweights = forces
            cfg["forces"] = 1
            cfg["force_box"] = [[int(s.start), int(s.stop - s.start)] for s in box]
        self.band = band
        self.cfg = cfg
        capacity.require_shape(self.shape, "step3d_periodic" if all(grid.periodic) else "step3d", mg_dtype)
        self.s = ext.Flow(cfg)
        # M-CG: the float64 cycle's stagnation log, read after the steps
        self.cg = CGWatch("Flow3D", self.s.cg_log, self.s.cg_log_reset)
        self._cg_pending = 0
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(self.dtype))
        for d in range(3):
            self.s.poisson_set(f"w{d}", mu[d])
        for k in range(1, nlev - 1):
            lev = self.hier["coarse"][k]
            st = store[k]
            if st is not None:  # by blocks (M1)
                for key in ("coef", "diag", "live"):
                    arr = st[key] if st[key].size else np.zeros(1, dtype=self.dtype)  # no block stored
                    self.s.poisson_set(f"{key}{k}", np.ascontiguousarray(arr))
                self.s.poisson_set(f"tslot{k}", np.ascontiguousarray(st["tslot"]))
                self.s.poisson_set(f"uni{k}", np.ascontiguousarray(st["uni"]))
                continue
            if lev["win"].size:
                self.s.poisson_set(f"coef{k}", cast(lev["win"].reshape((STENCIL,) + lev["win"].shape[3:])))
                self.s.poisson_set(f"diag{k}", cast(lev["diag"]))
                self.s.poisson_set(f"live{k}", cast(lev["live"]))
            self.s.poisson_set(f"uni{k}", cast(np.asarray(lev["uni"]).reshape(STENCIL)))
        self.s.poisson_set("inv", cast(self.hier["inverse"]))
        self.s.poisson_set("null", cast(self.hier["null"]))
        if self.tail_level is not None:
            tails = self.hier.setdefault("tails", {})
            if self.tail_level not in tails:
                tails[self.tail_level] = p3.tail3d(self.hier, self.tail_level)
            self.s.poisson_set("tail", cast(tails[self.tail_level]))
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                for e, plane in enumerate(side_planes(grid, side, d, s)):
                    if plane is not None:
                        self.s.set(f"side_d{d}_s{s}_c{e}", plane)
        if forces is not None:
            own = np.zeros(band["idx"].size, dtype=np.uint8)
            for d in range(3):
                sel = band["comp"] == d
                own[sel] = np.asarray(own_faces[d]).ravel()[band["idx"][sel]].astype(np.uint8)
            self.s.set("force_own", np.ascontiguousarray(own) if own.size else np.zeros(1, dtype=np.uint8))
            for d in range(3):
                self.s.set(f"force_w{d}", np.ascontiguousarray(np.asarray(fweights[d], dtype=np.float64)))
        for (d, s), plane in outw.items():
            self.s.set(f"outw_d{d}_s{s}", plane)
        if self.regions is not None:
            for (d, s), plane in outr.items():
                self.s.set(f"outr_d{d}_s{s}", plane)
            self.s.set("outr_total", self._outr_total)
        if band is not None and band["idx"].size:
            self.s.set("band_idx", np.ascontiguousarray(band["idx"]))
            self.s.set("band_comp", np.ascontiguousarray(band["comp"]))
            self.s.set("band_mu0", np.ascontiguousarray(band["mu0"]))
            self.s.set("band_mu1n", np.ascontiguousarray(band["mu1n"]))
            self.s.set("band_b", np.ascontiguousarray(band["body"]))
        if body_field:
            for d in range(3):
                self.s.set(f"body{d}", np.ascontiguousarray(np.asarray(imm.body[d], dtype=np.float64)))
        if factor == 3:
            self.s.set("factor_knots", knots)
            self.s.set("factor_values", values)
        elif factor:
            rows = np.zeros((int(factor_steps), 2, kf))
            for n in range(int(factor_steps)):
                t = n * self.dt
                rows[n, 0] = np.atleast_1d(np.asarray(inflow_factor(t), dtype=np.float64))
                rows[n, 1] = np.atleast_1d(np.asarray(inflow_factor(t + self.dt), dtype=np.float64))
            self.s.set("factors", np.ascontiguousarray(rows))
        self.prepared = False
        if prepare:
            self.prepare()

    def prepare(self) -> None:
        """Records the step (once; after the modules that join the recipe)."""
        if self.prepared:
            raise RuntimeError("Flow3D.prepare: already prepared")
        self.s.prepare()
        self.prepared = True

    # ---------------------------------------------------------------- state

    @property
    def controls(self) -> dict:
        """The control inputs this step takes, name -> shape (:mod:`fluidcraft.ref.control`)."""
        return {"inflow": ()} if getattr(self, "_inflow", (0,))[0] in (1, 2) else {}

    def set_inflow(self, g) -> None:
        """The inflow control: every following step takes the factors ``g`` (a scalar held over the step, or the pair
        at its start and end; one per profile), as the reference's ``control={"inflow": g}``, until it is set again.
        A pair repeats in every step until then (a ramp per step): to hold a factor over several steps give a scalar.
        Needs a tabulated inflow (``inflow_factor`` with ``factor_steps >= 1``); the table is rewritten and stays so
        (``set_state`` does not bring back the schedule of ``inflow_factor``)."""
        factor, kf, cap = getattr(self, "_inflow", (0, 1, 0))
        if factor not in (1, 2):
            raise RuntimeError("set_inflow: build the flow with inflow_factor and factor_steps >= 1")
        self.s.set("factors", inflow_rows(g, kf, cap))

    def set_state(self, u, phi=None, t: float = 0.0, step: int = 0) -> None:
        """Velocity ``u`` (three stored face arrays) and the reference's potential ``phi`` (``2 phi2``)."""
        for d in range(3):
            self.s.set(f"u{d}", np.ascontiguousarray(np.asarray(u[d], dtype=np.float64)))
        x2 = np.zeros(self.shape) if phi is None else 0.5 * np.asarray(phi, dtype=np.float64)
        self.s.set("x2", np.ascontiguousarray(x2))
        if self.cfg["warm"]:
            self.s.set("x1p", np.zeros(self.shape))
        self.s.set_time(float(t), int(step))
        self.s.refresh()

    def state(self):
        u = tuple(np.asarray(self.s.get_f64(f"u{d}", list(self.shape))) for d in range(3))
        return u, 2.0 * np.asarray(self.s.get_f64("x2", list(self.shape)))

    def time_state(self):
        t, dt, step = self.s.time_state()
        return {"t": float(t), "dt": float(dt), "step": int(step)}

    def history(self, n: int):
        rows = np.asarray(self.s.history(int(n)), dtype=np.float64).reshape(-1, 8)
        out = {"t": rows[:, 0], "dt": rows[:, 1]}
        for k, col in ((1, 2), (2, 5)):
            it, rr, bb = rows[:, col], rows[:, col + 1], rows[:, col + 2]
            out[f"iters{k}"] = it.astype(np.int64)
            out[f"relres{k}"] = np.sqrt(rr) / np.where(bb > 0.0, np.sqrt(bb), 1.0)
        return out

    @property
    def cells(self) -> int:
        return int(np.prod(self.shape))

    def diagnostics(self) -> dict:
        """Kinetic energy, enstrophy, the largest velocity and the largest divergence of the state."""
        d = self.s.diagnostics()
        return {"ek": d[0], "enstrophy": d[1], "umax": d[2], "max_div": d[3]}

    def run_until(self, t_end: float) -> int:
        """Steps until ``t`` reaches ``t_end`` (the adaptive policy's last step lands on it); the number taken."""
        if self.auto:
            raise NotImplementedError("run_until steps on the device without the float32 fallback: give mg_dtype")
        if self.cg.solves is None:
            self.cg.prime()
        n = int(self.s.run_until(float(t_end), 1 << 30))
        self._cg_pending += n
        self.cg_check()
        return n

    def advance(self, nsteps: int, sync: bool = True) -> None:
        if not self.auto:
            if self.cg.solves is None:
                self.cg.prime()
            self.s.advance(int(nsteps))
            self._cg_pending += int(nsteps)
            if sync:
                self.s.synchronize()
                self.cg_check()
            return
        # M-L0: step by step; the state before each step aside on the device; a stalled step done again in float64
        cap, tol2 = self.stall_iters, self.tol * self.tol
        for _ in range(int(nsteps)):
            self.s.snapshot()
            self.s.advance(1)
            r = self.s.last_solves()
            stalled = [k for k in (0, 1) if r[3 * k] >= cap and r[3 * k + 1] > tol2 * r[3 * k + 2]]
            if stalled:
                self._fall_back(stalled, r)

    def cg_check(self) -> list:
        """M-CG layers 2 and 3 for the steps since the last check (float64 cycle): the new log entries; raises
        :class:`fluidcraft.cuda.cg_guard.CGStagnation` when a solve's best residual is above ``accept`` times ``tol`` (the
        state is then not usable: no snapshot on this path)."""
        n, self._cg_pending = self._cg_pending, 0
        if n == 0:
            return []
        return self.cg.check(self.time_state()["step"] - n, n)

    def _twin_of(self):
        if self._twin is None:
            kw = dict(self._ctor)
            kw["mg_dtype"], kw["stall_iters"] = np.float64, self.stall_iters
            kw["regions"] = self.regions  # found once (None: one region, or the option off)
            self._twin = Flow3D(self.grid, self.nu, self.dt, self.bc, _hier=self.hier, **kw)
        return self._twin

    def _fall_back(self, stalled, r) -> None:
        self.s.restore()
        tw = self._twin_of()
        tw.s.copy_state_from(self.s)
        if tw.cg.solves is None:
            tw.cg.prime()
        tw.s.advance(1)
        # M-CG: the float64 step's solves (layers 2, 3); on layer 3 this object keeps the state before the step
        self.cg.events.extend(tw.cg.check(self.time_state()["step"], 1, state_valid=True))
        r64 = tw.s.last_solves()
        self.s.copy_state_from(tw.s)
        rec = {"step": self.time_state()["step"], "stages": [k + 1 for k in stalled],
               "iters_fp32": [int(r[0]), int(r[3])], "iters_fp64": [int(r64[0]), int(r64[3])]}
        self.fallbacks.append(rec)
        _log.warning("Flow3D: the float32 V-cycle stalled (%s); the step was done again in float64", rec)

    def stages(self) -> dict:
        """The stage fields of the last step (``buffers="staged"``), named as the reference's ``stages``."""
        if not self.cfg["buffers"]:
            raise ValueError("stages() needs buffers='staged'")
        shape = list(self.shape)
        out = {name: tuple(np.asarray(self.s.get_f64(f"{name}_{d}", shape)) for d in range(3))
               for name in ("f1", "mixed1", "u1", "w", "mixed2", "u2")}
        for name in ("phi1", "phi2"):
            out[name] = np.asarray(self.s.get_f64(name, shape))
        return out

    def force_history(self, n: int) -> np.ndarray:
        """The force sums of the last ``n`` steps (``forces``): ``[n][2 stages][6]``, the sums of mixed - f over the
        own faces (components 0..2, without the cell volume) and of the weights times the potential (3..5)."""
        cap = int(self.cfg["hist_cap"])
        h = np.asarray(self.s.get_f64("force_hist", [cap, 2, 6]))
        step = self.time_state()["step"]
        n = min(int(n), step, cap)
        rows = [(k % cap) for k in range(step - n, step)]
        return h[rows]

    def recipe(self) -> list[str]:
        return list(self.s.recipe())

    def describe(self) -> str:
        return self.s.describe()

    # ---------------------------------------------------------------- component checks (production buffers)

    def _put(self, prefix, u):
        for d in range(3):
            self.s.set(f"{prefix}{d}", np.ascontiguousarray(np.asarray(u[d], dtype=np.float64)))

    def _take(self, prefix):
        return tuple(np.asarray(self.s.get_f64(f"{prefix}{d}", list(self.shape))) for d in range(3))

    def fill(self, u, which: int = 0, step: int = 0):
        """The device fill of ``u`` with the factor row ``step`` (``which`` 0: at t, 1: at t + dt)."""
        self.s.set_time(step * self.dt, int(step))
        self._put("f", u)
        self.s.fill_field("f", int(which))
        return self._take("f")

    def correct(self, u):
        """The device outflow correction of ``u``."""
        self._put("f", u)
        self.s.correct_field("f")
        return self._take("f")

    def rhs(self, u):
        """The device momentum right-hand side of ``u`` (filled by the caller), as the reference's ``rhs``."""
        self._put("v", u)
        self.s.rhs_field("v", "f")
        return self._take("f")


class FlowGroup3D:
    """A periodic flow without a body split into ``parts`` slabs along axis 0 and stepped as one by
    ``_fluidcraft_step3d.FlowGroup``: every partition on the current GPU
    (loopback) or one per GPU (``devices``). The step equals :class:`Flow3D`'s with ``lz = plz = lz`` bit for bit
    (criteria F2). The interface follows :class:`Flow3D` (``set_state``,
    ``state``, ``advance``, ``history``, ``time_state``)."""

    def __init__(self, grid: Grid, nu: float, dt: float, parts: int, *, devices=None, convection=None,
                 tol: float = 1e-10, maxiter: int = 500, mg_dtype=np.float64, warm: str = "reference",
                 lz: int = 32, hist_cap: int = 65536, policy: str = "fixed", coef: float = 1.0,
                 fuse: bool = False, la: int = 1, bc=None, force=None, factor_table=None, outflow: str = "all",
                 coarse: str = "blocks",
                 imm=None, forces=None):
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        if grid.ndim != 3:
            raise NotImplementedError("FlowGroup3D: a 3D grid")
        if not grid.periodic[0] and int(la) != 1:
            raise NotImplementedError("FlowGroup3D: a bounded axis 0 needs la = 1 (MG3c)")
        if outflow not in ("all", "live"):
            raise NotImplementedError("FlowGroup3D: outflow 'all' or 'live' (MG3c)")
        bc = bd._check(grid, bc if bc is not None else (None, None, None))
        self.bc = bc
        if policy not in ("fixed", "adaptive"):
            raise ValueError(f"unknown policy {policy!r}")
        self.grid, self.shape = grid, tuple(grid.shape)
        self.h, self.nu, self.dt, self.tol = float(grid.h), float(nu), float(dt), float(tol)
        if imm is None:
            mu = tuple(np.ascontiguousarray(w) for w in grid.face_weights())
        else:  # a fixed body (MG3d): the weights of Flow3D with imm
            if float(np.max(np.abs(np.asarray(imm.sigma)))) != 0.0:
                raise NotImplementedError("sigma != 0 (deforming bodies) is not supported")
            mu = tuple(np.ascontiguousarray(np.asarray(m, dtype=np.float64)) for m in bd.poisson_weights(imm, grid))
        # coarse: "blocks" (default, as Flow3D) stores the coarse levels of a bounded grid by blocks (MT); "whole" as before
        P = p3.PoissonPartitions3D(mu, self.h, int(parts), int(lz), mg_dtype, self.tol, int(maxiter),
                                 "window", None, None, int(la), grid.periodic, coarse=coarse)
        # bounded sides on axes 1, 2 (MG3b, as Flow3D's configuration): kinds, values (planes cut along axis 0)
        kinds = [[-1, -1] for _ in range(3)]
        speeds = [[0.0, 0.0] for _ in range(3)]
        backflow = [[0, 0] for _ in range(3)]
        profiles = [[0, 0] for _ in range(3)]
        planes = {}
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                if isinstance(side.velocity, tuple):
                    raise NotImplementedError("FlowGroup3D: inflow profiles (MG3b takes plain values)")
                kinds[d][s] = KIND[side.kind]
                speeds[d][s] = float(side.speed or 0.0)
                backflow[d][s] = int(bool(getattr(side, "backflow", False)))
                for e, plane in enumerate(side_planes(grid, side, d, s)):
                    if plane is not None:
                        planes[(d, s, e)] = plane
        factor, kf, knots, values = 0, 1, None, None
        if factor_table is not None:
            knots = np.ascontiguousarray(np.asarray(factor_table[0], dtype=np.float64))
            values = np.asarray(factor_table[1], dtype=np.float64)
            values = np.ascontiguousarray(values.reshape(values.shape[0], -1))
            factor, kf = 3, values.shape[1]
        # the outflow faces corrected (as Flow3D: every boundary face, or those next to a live cell)
        count = 0
        live = ~np.asarray(bd.dead_cells(tuple(jax.numpy.asarray(m) for m in mu)))
        for d, s, mask, _ in bd.outflow_faces(grid, bc):
            m = mask & np.asarray(bd.inner_live(live, d, s)) if outflow == "live" else mask
            count += int(np.sum(m))
        has_outflow = any(sd is not None and any(x.kind == "outflow" for x in sd) for sd in bc)
        self.P, self.slabs, self.index, self.halo = P, P.slabs, P.index, P.halo
        # the band of a fixed body, cut to the partitions (the faces in their own planes, local indices)
        band, body_field, bands = None, 0, []
        if imm is not None:
            band = band_of(imm, self.shape)
            body_field = int(any(float(np.max(np.abs(np.asarray(b)))) != 0.0 for b in imm.body))
            plane = self.shape[1] * self.shape[2]
            z = band["idx"].astype(np.int64) // plane
            gown = None
            if forces is not None:  # the body's own faces per band face, from the global masks (MG3d2)
                gown = np.zeros(band["idx"].size, dtype=np.uint8)
                for d in range(3):
                    m = band["comp"] == d
                    gown[m] = np.asarray(forces[0][d]).ravel()[band["idx"][m]].astype(np.uint8)
            for s0, own in self.slabs:
                sel = (z >= s0) & (z < s0 + own)
                b = {"idx": np.ascontiguousarray((band["idx"][sel].astype(np.int64) - s0 * plane).astype(np.int32)),
                     "comp": np.ascontiguousarray(band["comp"][sel]),
                     "mu0": np.ascontiguousarray(band["mu0"][sel]),
                     "mu1n": np.ascontiguousarray(band["mu1n"][sel]),
                     "body": np.ascontiguousarray(band["body"][sel])}
                if gown is not None:  # ordered by chunk, with the offsets of the own chunks (force_slab)
                    b["own"] = np.ascontiguousarray(gown[sel])
                    b, b["chunk"] = band_by_chunk(b, (own + 2 * self.halo,) + self.shape[1:], int(lz), own // int(lz))
                bands.append(b)
        self.bands = bands
        if forces is not None and imm is None:
            raise ValueError("forces need a body (imm)")
        self.warm = {"reference": 0, "extrapolate": 1}[warm]
        cfgs = []
        for i, (s0, own) in enumerate(self.slabs):
            nloc = own + 2 * self.halo
            cfg = {"n": [nloc, self.shape[1], self.shape[2]], "h": self.h, "nu": self.nu,
                   "policy": 0 if policy == "fixed" else 1, "coef": float(coef),
                   "dt": self.dt if policy == "fixed" else 0.0, "scheme": scheme_code(convection), "tol": self.tol,
                   "lz": int(lz), "hist_cap": int(hist_cap), "warm": self.warm, "buffers": 0, "host": 0,
                   "periodic": [int(p) for p in grid.periodic], "ghost": [int(g) for g in grid.ghost],
                   "poisson": dict(P.cfgs[i]),
                   "part": 1, "p_own": int(own), "p_start": int(s0), "p_halo": self.halo, "p_n0": int(self.shape[0])}
            if fuse:
                cfg["fuse"] = 1
            if not all(grid.periodic):
                cfg.update({"side_kind": kinds, "side_speed": speeds, "side_backflow": backflow,
                            "side_profiles": profiles, "factor": factor, "factor_k": kf, "factor_cap": 0,
                            "factor_nk": int(len(knots)) if factor == 3 else 0,
                            "outflow_live": {"all": 0, "live": 1}[outflow],
                            "outflow_area": self.h * self.h * count})
                if has_outflow:
                    cfg["side_slab"] = 1
            if force is not None:
                cfg.update({"force": 1, "force_c": [float(a) for a in force]})
            if imm is not None:
                cfg.update({"body": 1, "band_count": int(bands[i]["idx"].size), "body_field": body_field})
            if forces is not None:  # MG3d2: the box in global coordinates, the sums by axis-0 chunks
                cfg.update({"forces": 1, "force_slab": 1,
                            "force_box": [[int(sl.start), int(sl.stop - sl.start)] for sl in forces[1]]})
            cfgs.append(cfg)
        self.cfgs = cfgs
        self.devices = [] if devices is None else [int(d) for d in devices]
        self.g = ext.FlowGroup(cfgs, self.devices)
        for i in range(len(self.slabs)):
            for name, arr in P.uploads(i):
                self.g.poisson_set(i, name, arr)
            for (d, s, e), plane in planes.items():  # (K, n_p, n_q): axis 0 is p for d = 1, 2; none for d = 0
                arr = plane if d == 0 else plane[:, self.index[i]]
                self.g.set(i, f"side_d{d}_s{s}_c{e}", np.ascontiguousarray(arr))
            if factor == 3:
                self.g.set(i, "factor_knots", knots)
                self.g.set(i, "factor_values", values)
            if imm is not None:
                bi = bands[i]
                if bi["idx"].size:
                    self.g.set(i, "band_idx", bi["idx"])
                    self.g.set(i, "band_comp", bi["comp"])
                    self.g.set(i, "band_mu0", bi["mu0"])
                    self.g.set(i, "band_mu1n", bi["mu1n"])
                    self.g.set(i, "band_b", bi["body"])
                if body_field:
                    for d in range(3):
                        self.g.set(i, f"body{d}", np.ascontiguousarray(
                            np.asarray(imm.body[d], dtype=np.float64)[self.index[i]]))
                if forces is not None:
                    self.g.set(i, "force_own", bi["own"] if bi["own"].size else np.zeros(1, dtype=np.uint8))
                    self.g.set(i, "band_chunk", bi["chunk"])
                    for d in range(3):
                        self.g.set(i, f"force_w{d}", np.ascontiguousarray(np.asarray(forces[2][d], dtype=np.float64)))
        self.g.prepare()
        # M-CG (CG-d): every partition logs the same decisions (global r.r);
        # partition 0's log is the group's, the others are compared with it after the steps
        self.cg = CGWatch("FlowGroup3D", lambda: self.g.cg_log(0))

    def _local(self, i, a):
        return np.ascontiguousarray(np.asarray(a, dtype=np.float64)[self.index[i]])

    def set_state(self, u, phi=None, t: float = 0.0, step: int = 0) -> None:
        x2 = np.zeros(self.shape) if phi is None else 0.5 * np.asarray(phi, dtype=np.float64)
        for i in range(len(self.slabs)):
            for d in range(3):
                self.g.set(i, f"u{d}", self._local(i, u[d]))
            self.g.set(i, "x2", self._local(i, x2))
            if self.warm:
                self.g.set(i, "x1p", self._local(i, np.zeros(self.shape)))
        self.g.set_time(float(t), int(step))
        self.g.refresh()

    def _gather(self, name):
        parts = []
        for i, (s0, own) in enumerate(self.slabs):
            loc = self.g.get_f64(i, name, [own + 2 * self.halo, self.shape[1], self.shape[2]])
            parts.append(np.asarray(loc)[:own])
        return np.concatenate(parts, axis=0)

    def state(self):
        u = tuple(self._gather(f"u{d}") for d in range(3))
        return u, 2.0 * self._gather("x2")

    def time_state(self, i: int = 0):
        t, dt, step = self.g.time_state(int(i))
        return {"t": float(t), "dt": float(dt), "step": int(step)}

    def history(self, n: int, i: int = 0):
        rows = np.asarray(self.g.history(int(i), int(n)), dtype=np.float64).reshape(-1, 8)
        out = {"t": rows[:, 0], "dt": rows[:, 1]}
        for k, col in ((1, 2), (2, 5)):
            it, rr, bb = rows[:, col], rows[:, col + 1], rows[:, col + 2]
            out[f"iters{k}"] = it.astype(np.int64)
            out[f"relres{k}"] = np.sqrt(rr) / np.where(bb > 0.0, np.sqrt(bb), 1.0)
        return out

    def force_hist_raw(self, i: int = 0) -> np.ndarray:
        """The whole force history ring of partition ``i`` (MG3d2; the same on every partition)."""
        cap = int(self.cfgs[0]["hist_cap"])
        return np.asarray(self.g.get_f64(int(i), "force_hist", [cap, 2, 6]))

    def history_raw(self, n: int, i: int = 0) -> np.ndarray:
        return np.asarray(self.g.history(int(i), int(n)), dtype=np.float64)

    def advance(self, nsteps: int) -> None:
        if self.cg.solves is None:
            self.cg.prime()
        self.g.advance(int(nsteps))
        logs = [list(self.g.cg_log(i)) for i in range(len(self.slabs))]
        if any(lg != logs[0] for lg in logs[1:]):
            raise RuntimeError("FlowGroup3D: the partitions' CG stagnation logs differ (M-CG, CG-d)")
        self.cg.check(self.time_state()["step"] - int(nsteps), int(nsteps))
