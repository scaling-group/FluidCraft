"""Python side of moving rigid bodies on the bounded flow of the 3D step (``cuda/step3d``, ``Rigid`` of the
extension ``_fluidcraft_step3d``; valve case V1 and V3).

The step is :func:`fluidcraft.ref.free_body.make_coupled_step` with ``bc`` for one free rigid sphere (six degrees of
freedom, ``walls=None``, no mount, no influence policy) and :func:`fluidcraft.ref.hinged.make_hinged_step` for boxes
hinged about fixed axes (one degree of freedom each, stops): every stage rebuilds the bodies' geometry, the Poisson
weights and the multigrid hierarchy on the device, solves the pressure and one influence function per unknown and
the Schur system on all unknowns, all inside one CUDA graph per step. A face belongs to the first body that is
strictly nearest.

The 3D step's bounded flow keeps the prescribed boundary faces (``prescribed="kept"``) and corrects the outflow in
proportion to mu0 (``outflow="weighted"``); the reference's coupled step uses the defaults of
:mod:`fluidcraft.ref.boundary` (``"mixed"``, ``"all"``). The two are the same arithmetic as long as the bodies' bands
stay clear of the bounded sides (the mixing is then the identity on every boundary and ghost face and every outflow
face has mu0 = 1), which :meth:`Rigid3D.clear` checks.

The device keeps ``x2 = phi2``; the reference's state holds ``phi = 2 phi2``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .. import capacity
from ..ref import boundary as bd
from ..ref.bdim import immersion
from ..ref.grid import Grid
from ..ref.hinged import LEAFLET_PAR, ROOT_PAR, box_sdf, leaflet_sdf, root_sdf, tube_sdf
from . import step3d as c3
from . import poisson3d as p3
from .schemes import scheme_code

KK, NBMAX = 8, 4  # rigid.cuh: kK, kMaxBodies


def _control_vector(force, k: int) -> list:
    """A control force of exactly ``k`` entries (shape ``(k,)``), as Python floats."""
    a = np.asarray(force, dtype=np.float64)
    if a.shape != (int(k),):
        raise ValueError(f"set_control: shape ({int(k)},) (one entry per unknown), got {a.shape}")
    return [float(v) for v in a]


def sphere_sdf(radius: float):
    """The signed distance of a sphere about ``xc`` as the reference's ``RigidBody.sdf`` takes it (``d > 0`` in
    the fluid); the device evaluates the same expression (rigid.cuh, body_sdf)."""
    def sdf(points, xc):
        dx = [points[e] - xc[e] for e in range(3)]
        q = jnp.sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2])
        qs = jnp.where(q > 0.0, q, 1.0)
        return q - radius, tuple(c / qs for c in dx)
    return sdf


def sphere(radius: float, xc, density_ratio: float, force=(0.0,) * 6) -> dict:
    """A free sphere: six unknowns (V, Omega about its centre); ``force`` the generalized external force over rho_f."""
    return {"shape": 0, "radius": float(radius), "xc": tuple(float(v) for v in xc),
            "density_ratio": float(density_ratio), "force": [float(f) for f in force]}


def hinged_box(hs, c0, hinge, axis, density_ratio: float = 1.0, e0=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
               lower=None, upper=None, torque: float = 0.0, angle: float = 0.0) -> dict:
    """A box hinged about a fixed axis (:func:`fluidcraft.ref.hinged.box_sdf`): one unknown, the angular velocity."""
    return {"shape": 1, "hs": [float(v) for v in hs], "c0": [float(v) for v in c0], "hinge": [float(v) for v in hinge],
            "axis": [float(v) for v in axis], "e0": [[float(v) for v in r] for r in e0],
            "lower": -1e300 if lower is None else float(lower), "upper": 1e300 if upper is None else float(upper),
            "density_ratio": float(density_ratio), "force": [float(torque), 0.0, 0.0, 0.0, 0.0, 0.0],
            "angle": float(angle)}


def hinged_leaflet(par, hinge, axis, density_ratio: float = 1.0, c0=(0.0, 0.0, 0.0),
                   e0=((1, 0, 0), (0, 1, 0), (0, 0, 1)), lower=None, upper=None, torque: float = 0.0,
                   angle: float = 0.0) -> dict:
    """A curved leaflet hinged about a fixed axis (:func:`fluidcraft.ref.hinged.leaflet_sdf`, ``par`` its 18 numbers): a
    hinged body of form 1, one unknown, the angular velocity."""
    if len(par) != LEAFLET_PAR:
        raise ValueError(f"a leaflet takes {LEAFLET_PAR} parameters")
    spec = hinged_box((0.0, 0.0, 0.0), c0, hinge, axis, density_ratio, e0, lower, upper, torque, angle)
    spec.update(form=1, par=[float(v) for v in par])
    return spec


def root(par, axis=(1.0, 0.0, 0.0)) -> dict:
    """Fixed walls of an aortic root with a valve housing (:func:`fluidcraft.ref.hinged.root_sdf`, ``par`` its 16 numbers):
    the walls of form 1, no unknown, the first body."""
    if len(par) != ROOT_PAR:
        raise ValueError(f"a root takes {ROOT_PAR} parameters")
    return {"shape": 2, "form": 1, "radius": 0.0, "axis": [float(v) for v in axis], "par": [float(v) for v in par]}


def body_sdf(spec: dict):
    """``sdf(points, position)`` of a body spec: the centre of a sphere, the angle of a hinged body (walls ignore it)."""
    form = spec.get("form", 0)
    if spec["shape"] == 0:
        return sphere_sdf(spec["radius"])
    if spec["shape"] == 2:
        walls = (root_sdf(spec["axis"], spec["par"]) if form == 1
                 else tube_sdf(spec["radius"], spec["c0"], spec["axis"]))[0]
        return lambda points, position: walls(points)
    if form == 1:
        return leaflet_sdf(spec["hinge"], spec["axis"], spec["c0"], spec["e0"], spec["par"])
    return box_sdf(spec["hinge"], spec["axis"], spec["c0"], spec["e0"], spec["hs"])


def dof_of(spec: dict) -> int:
    return {0: 6, 1: 1, 2: 0}[spec["shape"]]


def _position(spec: dict, xc=None, angle=None):
    if spec["shape"] == 0:
        return tuple(spec["xc"] if xc is None else xc)
    if spec["shape"] == 2:
        return None
    return spec["angle"] if angle is None else angle


def immersion_of(grid: Grid, specs, positions=None, eps_cells: float = 1.0):
    """The immersion of the bodies at rest at their positions (the nearest body owns a face, first wins ties)."""
    positions = [_position(s) for s in specs] if positions is None else positions
    dist, normal = [], []
    for d in range(3):
        pts = tuple(jnp.asarray(p) for p in grid.faces(d))
        best = nb = None
        for s, pos in zip(specs, positions):
            dd, nn = body_sdf(s)(pts, pos)
            if best is None:
                best, nb = dd, tuple(nn)
            else:
                o = dd < best
                best = jnp.where(o, dd, best)
                nb = tuple(jnp.where(o, a, b) for a, b in zip(nn, nb))
        dist.append(best)
        normal.append(nb)
    body = [jnp.zeros(grid.shape) for _ in range(3)]
    return immersion(dist, normal, body, eps_cells * grid.h, jnp.zeros(grid.shape))


def sphere_immersion(grid: Grid, radius: float, xc, eps_cells: float = 1.0):
    """The immersion of one sphere at ``xc`` at rest."""
    return immersion_of(grid, [sphere(radius, xc, 1.0)], [tuple(xc)], eps_cells)


def clearance_of(grid: Grid, specs, positions, eps_cells: float = 1.0) -> float:
    """The smallest distance from a bounded side's faces to the nearest body minus eps, in cells (negative: a band
    reaches a side)."""
    eps = eps_cells * grid.h
    gaps = []
    for d in range(3):
        if grid.periodic[d]:
            continue
        pts = tuple(jnp.asarray(p) for p in grid.faces(d))
        for side in (0, 1):
            k = grid.boundary_index(d, side)
            plane = tuple(jnp.take(p, k, axis=d) for p in pts)
            best = None
            for s, pos in zip(specs, positions):
                dd = body_sdf(s)(plane, pos)[0]
                best = dd if best is None else jnp.minimum(best, dd)
            gaps.append(float(jnp.min(best)) - eps)
    return min(gaps) / grid.h if gaps else float("inf")


class Rigid3D:
    """Rigid bodies in a bounded flow on the GPU.

    ``grid``, ``nu``, ``dt``, ``bc``, ``convection``, ``tol``, ``maxiter``, ``mg_dtype``, ``inflow_factor``,
    ``factor_steps``, ``host``, ``lz``, ``plz``: as :class:`fluidcraft.cuda.step3d.Flow3D` (fixed step, reference warm
    start, production buffers). ``bodies``: specs of :func:`sphere` and :func:`hinged_box` (at most 4, at most 8
    unknowns); or one sphere by ``radius``, ``xc``, ``density_ratio``, ``force``. ``eps_cells``: the BDIM half width
    in cells.
    """

    def __init__(self, grid: Grid, nu: float, dt: float, bc, *, bodies=None, radius=None, xc=None,
                 density_ratio=None, force=(0.0,) * 6, eps_cells: float = 1.0, convection=None, tol: float = 1e-10,
                 maxiter: int = 500, mg_dtype="auto", inflow_factor=None, factor_steps: int = 0,
                 outflow: str = "weighted", host: bool = False, lz: int = 0, plz: int = 0, hist_cap: int = 4096,
                 check_clear: bool = True, factor_table=None, coarse: str = "blocks", block_capacity: float = 2.0, block_margin: int = 64,
                 gal_region: bool = True, region_shift: int = 4, stall_iters: int = c3.STALL_ITERS, _hier=None,
                 cg_mode=None, _cg=None, side_slab: bool = False):
        ext = self._setup(grid, nu, dt, bc, bodies=bodies, radius=radius, xc=xc, density_ratio=density_ratio,
                          force=force, eps_cells=eps_cells, convection=convection, tol=tol, maxiter=maxiter,
                          mg_dtype=mg_dtype, inflow_factor=inflow_factor, factor_steps=factor_steps, outflow=outflow,
                          host=host, lz=lz, plz=plz, hist_cap=hist_cap, check_clear=check_clear,
                          factor_table=factor_table, coarse=coarse, block_capacity=block_capacity,
                          block_margin=block_margin, gal_region=gal_region, region_shift=region_shift,
                          stall_iters=stall_iters, _hier=_hier, cg_mode=cg_mode, _cg=_cg,
                          side_slab=side_slab)
        capacity.require_shape(grid.shape, "rigid3d", mg_dtype)
        self.s = ext.Rigid(self.cfg, self.body_cfg)
        # M-CG: the pressure and influence solves' stagnation log (float64 cycle)
        self.cg = c3.CGWatch("Rigid3D", self.s.cg_log)
        self._upload(self.s)
        self.s.prepare()

    def _setup(self, grid: Grid, nu: float, dt: float, bc, *, bodies=None, radius=None, xc=None,
                 density_ratio=None, force=(0.0,) * 6, eps_cells: float = 1.0, convection=None, tol: float = 1e-10,
                 maxiter: int = 500, mg_dtype="auto", inflow_factor=None, factor_steps: int = 0,
                 outflow: str = "weighted", host: bool = False, lz: int = 0, plz: int = 0, hist_cap: int = 4096,
                 check_clear: bool = True, factor_table=None, coarse: str = "blocks", block_capacity: float = 2.0, block_margin: int = 64,
                 gal_region: bool = True, region_shift: int = 4, stall_iters: int = c3.STALL_ITERS, _hier=None,
                 cg_mode=None, _cg=None, side_slab: bool = False):
        ctor = {k: v for k, v in locals().items() if k not in ("self", "grid", "nu", "dt", "bc", "_hier")}
        ext = c3.extension()
        if ext is None or not hasattr(ext, "Rigid"):
            raise RuntimeError(c3.unavailable_reason())
        if grid.ndim != 3 or all(grid.periodic):
            raise ValueError("a bounded 3D grid")
        if bodies is None:
            bodies = [sphere(radius, xc, density_ratio, force)]
        self.specs = [dict(b) for b in bodies]
        self.K = sum(dof_of(b) for b in self.specs)
        if len(self.specs) > NBMAX or self.K > KK:
            raise ValueError("at most 4 bodies and 8 unknowns")
        bc = bd._check(grid, bc)
        self.grid, self.bc = grid, bc
        self.shape = tuple(grid.shape)
        # the CG tolerance mode: "verify" or "compute" sets tol and the layer-2
        # acceptance factor; None keeps tol as given (acceptance 100 tol), as before
        self._cgm = None if cg_mode is None else c3.cg_mode_of(cg_mode)
        if self._cgm is not None:
            tol = self._cgm["tol"]
        self.cg_mode = "explicit" if self._cgm is None else self._cgm["mode"]
        self.h, self.nu, self.dt, self.tol = float(grid.h), float(nu), float(dt), float(tol)
        self.eps_cells = float(eps_cells)
        positions = [_position(s) for s in self.specs]
        if check_clear and clearance_of(grid, self.specs, positions, eps_cells) < 0.0:
            raise ValueError("a body's band reaches a bounded side")
        # mg_dtype "auto" (M-L0, the default): the float32 V-cycle with at most
        # stall_iters CG iterations per solve (pressure and influence functions); a step in which a solve stalls is done
        # again from the same state by a float64 twin (built at the first stall) and recorded in `fallbacks`. Host-driven
        # (host=True): the float64 V-cycle, as before.
        self.auto = isinstance(mg_dtype, str)
        if self.auto and mg_dtype != "auto":
            raise ValueError(f"mg_dtype: a numpy float type or 'auto', got {mg_dtype!r}")
        if self.auto and host:
            self.auto, mg_dtype = False, np.float64
        if self.auto:
            mg_dtype, maxiter = np.float32, min(int(maxiter), int(stall_iters))
        self.mg_mode = "auto" if self.auto else np.dtype(mg_dtype).name
        self.stall_iters = int(stall_iters)
        self._ctor, self._twin, self.fallbacks = ctor, None, []
        self.dtype = np.dtype(mg_dtype)
        imm = immersion_of(grid, self.specs, positions, eps_cells)
        mu = tuple(np.ascontiguousarray(np.asarray(m, dtype=np.float64)) for m in bd.poisson_weights(imm, grid))
        self.hier = p3.hierarchy3d(mu, self.h, "window", grid.periodic) if _hier is None else _hier
        shapes, flags = self.hier["shapes"], self.hier["flags"]
        nlev = len(shapes)
        pcfg = {"n": list(self.shape), "h": self.h, "levels": nlev, "lshape": [list(s) for s in shapes],
                "coarsen": [[int(f) for f in fl] for fl in flags],
                "wstart": [[0, 0, 0]] + [[int(v) for v in self.hier["coarse"][k]["start"]] for k in range(1, nlev)],
                "wwidth": [[0, 0, 0]] + [[int(v) for v in self.hier["coarse"][k]["win"].shape[3:]]
                                         for k in range(1, nlev)],
                "mg_f32": int(self.dtype == np.float32), "tol": self.tol, "maxiter": int(maxiter),
                "tail_level": -1, "lz": int(plz), "periodic": [int(p) for p in grid.periodic]}
        if _cg is not None:  # M-CG, tests only: (stag_k, accept) of the float64 cycle's guard (defaults 20, 100)
            pcfg["stag_k"], pcfg["accept"] = int(_cg[0]), float(_cg[1])
        elif self._cgm is not None:
            pcfg["accept"] = float(self._cgm["accept"])
        self.cg_accept = float(pcfg.get("accept", 100.0))
        # coarse levels by blocks: the device stores each rebuilt level in poisson3d's
        # block layout (rigid.cuh blk_mark, blk_scan, blk_gather); the capacity of level k in blocks is
        # block_capacity times the blocks this construction-time hierarchy stores, plus block_margin (an overflow on the
        # device raises after the advance). The uniform stencil is the most frequent one of this hierarchy.
        if coarse not in ("blocks", "whole"):
            raise ValueError(f"coarse must be 'blocks' or 'whole', got {coarse!r}")
        store = [None] * nlev
        if coarse == "blocks" and self.hier["mode"] == "full":
            for k in range(1, nlev - 1):
                store[k] = p3.block_store(self.hier["coarse"][k], self.dtype, dedup=False)
        caps = [-1] * nlev
        for k, st in enumerate(store):
            if st is not None:
                caps[k] = int(min(st["tslot"].size, int(np.ceil(block_capacity * st["slots"])) + int(block_margin)))
        if any(c >= 0 for c in caps):
            pcfg["ctiled"] = 1
            pcfg["ctile"] = caps
        self.store, self.block_caps = store, caps
        kinds = [[-1, -1] for _ in range(3)]
        speeds = [[0.0, 0.0] for _ in range(3)]
        backflow = [[0, 0] for _ in range(3)]
        profiles = [[0, 0] for _ in range(3)]
        nprof = 0
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                kinds[d][s] = c3.KIND[side.kind]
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
            values = np.ascontiguousarray(values.reshape(len(knots), -1))
            factor, kf = 3, values.shape[1]
            if nprof and kf != nprof:
                raise ValueError("factor_table needs one column per profile")
        elif inflow_factor is not None:
            factor, kf = (2, nprof) if nprof else (1, 1)
            if factor_steps < 1:
                raise ValueError("a time-dependent inflow needs factor_steps >= 1")
        elif nprof:
            raise ValueError("inflow sides given by profiles need inflow_factor")
        self._inflow = (factor, kf, int(factor_steps))
        live = ~np.asarray(bd.dead_cells(tuple(jnp.asarray(m) for m in mu)))
        mu0 = [np.asarray(m, dtype=np.float64) for m in imm.mu0]
        count, outw = 0.0, {}
        if outflow not in bd.OUTFLOW_MODES:
            raise ValueError(f"outflow must be one of {bd.OUTFLOW_MODES}")
        for d, s, mask, _ in bd.outflow_faces(grid, bc):
            m = mask & np.asarray(bd.inner_live(live, d, s)) if outflow in ("live", "weighted") else mask
            if outflow == "weighted":
                count += float(np.sum(np.where(m, mu0[d], 0.0)))
                outw[(d, s)] = np.ascontiguousarray(np.take(mu0[d], grid.boundary_index(d, s), axis=d))
            else:
                count += int(np.sum(m))
        cfg = {"n": list(self.shape), "h": self.h, "nu": self.nu, "policy": 0, "coef": 1.0, "dt": self.dt,
               "scheme": scheme_code(convection), "tol": self.tol, "lz": int(lz), "hist_cap": 65536, "warm": 0,
               "buffers": 0, "host": int(bool(host)), "periodic": [int(p) for p in grid.periodic],
               "ghost": [int(g) for g in grid.ghost], "side_kind": kinds, "side_speed": speeds, "side_backflow": backflow,
               "side_profiles": profiles, "factor": factor, "factor_k": kf,
               "factor_cap": int(factor_steps) if factor in (1, 2) else 0,
               "factor_nk": int(len(factor_table[0])) if factor == 3 else 0,
               "outflow_live": {"all": 0, "live": 1, "weighted": 2}[outflow], "outflow_area": self.h * self.h * count,
               "moving": 1, "poisson": pcfg}
        if side_slab:  # the outflow sums by axis-0 chunks (FlowConfig::side_slab, MG3c, MG3f); absent: as before
            cfg["side_slab"] = 1
        dev_bodies = []
        for b in self.specs:
            e = {k: v for k, v in b.items() if k not in ("xc", "angle")}
            dev_bodies.append(e)
        body = {"eps": self.eps_cells * self.h, "hist_cap": int(hist_cap), "bodies": dev_bodies}
        # Galerkin near the bodies: the level-0 region widths in cells, the span of
        # the moving bodies' bounding spheres (a sphere about its centre, a hinged box about its hinge with radius
        # |c0| + |hs|) plus eps + h, the device's rounding (8 cells) and region_shift cells of motion per rebuild on
        # each side; every rebuild whole when off, or when a moving body has no bounding sphere (form 1).
        self.region = None
        moving = [b for b in self.specs if b["shape"] in (0, 1)]
        if gal_region and moving and all(int(b.get("form", 0)) == 0 for b in moving):
            lo, hi = [np.inf] * 3, [-np.inf] * 3
            for b in moving:
                if b["shape"] == 0:
                    c, R = np.asarray(b["xc"], dtype=float), float(b["radius"])
                else:
                    c = np.asarray(b["hinge"], dtype=float)
                    R = float(np.linalg.norm(b["c0"]) + np.linalg.norm(b["hs"]))
                R += self.eps_cells * self.h + self.h
                for e in range(3):
                    lo[e], hi[e] = min(lo[e], c[e] - R), max(hi[e], c[e] + R)
            self.region = [int(min(self.shape[e], int(np.ceil((hi[e] - lo[e]) / self.h)) + 8 + 2 * int(region_shift)))
                           for e in range(3)]
            body["region"] = self.region
        self.cfg, self.body_cfg = cfg, body
        self._up = {"mu": mu, "store": store, "caps": caps, "nlev": nlev, "bc": bc, "outw": outw,
                    "factor": factor, "kf": kf, "knots": locals().get("knots"), "values": locals().get("values"),
                    "inflow_factor": inflow_factor, "factor_steps": factor_steps}
        return ext

    def _upload(self, t, idx=None):
        """The uploads of the construction into ``t`` (the extension's Rigid, or one partition's): the
        arrays with an axis 0 cut to the local planes ``idx`` when given (MG3f)."""
        u_ = self._up
        mu, store, caps, nlev, bc, outw = u_["mu"], u_["store"], u_["caps"], u_["nlev"], u_["bc"], u_["outw"]
        factor, kf, knots, values = u_["factor"], u_["kf"], u_["knots"], u_["values"]
        inflow_factor, factor_steps = u_["inflow_factor"], u_["factor_steps"]
        grid = self.grid
        sl = (lambda a: a) if idx is None else (lambda a: np.ascontiguousarray(np.asarray(a)[idx]))
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(self.dtype))
        for d in range(3):
            t.poisson_set(f"w{d}", sl(mu[d]))
        for k in range(1, nlev - 1):
            lev = self.hier["coarse"][k]
            st = store[k]
            if st is not None:  # M2a: capacity-sized block arrays (the device rewrites them at every rebuild)
                wc = caps[k] * 64
                coef = np.zeros((p3.STENCIL, wc), dtype=self.dtype)
                diag = np.ones(wc, dtype=self.dtype)
                live = np.zeros(wc, dtype=self.dtype)
                n = min(st["slots"] * 64, wc)  # more than the capacity: the device reports it at the first advance
                coef[:, :n] = st["coef"].reshape(p3.STENCIL, st["slots"] * 64)[:, :n]
                diag[:n], live[:n] = st["diag"][:n], st["live"][:n]
                one = lambda a: np.ascontiguousarray(a.reshape(-1)) if a.size else np.zeros(1, dtype=self.dtype)
                t.poisson_set(f"coef{k}", one(coef))
                t.poisson_set(f"diag{k}", one(diag))
                t.poisson_set(f"live{k}", one(live))
                t.poisson_set(f"tslot{k}", np.ascontiguousarray(st["tslot"]))
                t.poisson_set(f"uni{k}", np.ascontiguousarray(st["uni"]))
                t.set_block_uni(k, np.ascontiguousarray(st["uni"]))
                continue
            if lev["win"].size:
                t.poisson_set(f"coef{k}", cast(lev["win"].reshape((p3.STENCIL,) + lev["win"].shape[3:])))
                t.poisson_set(f"diag{k}", cast(lev["diag"]))
                t.poisson_set(f"live{k}", cast(lev["live"]))
            t.poisson_set(f"uni{k}", cast(np.asarray(lev["uni"]).reshape(p3.STENCIL)))
        t.poisson_set("inv", cast(self.hier["inverse"]))
        t.poisson_set("null", cast(self.hier["null"]))
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                for e, plane in enumerate(c3.side_planes(grid, side, d, s)):
                    if plane is not None:
                        t.set(f"side_d{d}_s{s}_c{e}", plane if idx is None or d == 0 else np.ascontiguousarray(plane[:, idx]))
        for (d, s), plane in outw.items():
            t.set(f"outw_d{d}_s{s}", plane if idx is None or d == 0 else np.ascontiguousarray(np.asarray(plane)[idx]))
        if factor == 3:
            t.set("factor_knots", knots)
            t.set("factor_values", values)
        elif factor:
            rows = np.zeros((int(factor_steps), 2, kf))
            for n in range(int(factor_steps)):
                # the time is `tn` (`t` names the upload target)
                tn = n * self.dt
                rows[n, 0] = np.atleast_1d(np.asarray(inflow_factor(tn), dtype=np.float64))
                rows[n, 1] = np.atleast_1d(np.asarray(inflow_factor(tn + self.dt), dtype=np.float64))
            t.set("factors", np.ascontiguousarray(rows))
        # M2a: each block-stored level's uniform stencil from the device's own rebuild of the construction-time state
        # (the device's Galerkin may round differently from the reference hierarchy's): the most frequent stencil of
        # cell (1, 2, 4) of the blocks, in the cycle precision
        self.uni_device_equals_reference = {}
        if any(st is not None for st in store):
            xc = [tuple(s.get("xc", (0.0, 0.0, 0.0))) for s in self.specs]
            theta = [float(s.get("angle", 0.0)) for s in self.specs]
            t.set_body([0.0] * self.K, [0.0] * self.K, [float(v) for c in xc for v in c], theta, 0.0, 0)
            for k, st in enumerate(store):
                if st is None:
                    continue
                smp = np.asarray(t.level_samples(k), dtype=np.float64).reshape(-1, p3.STENCIL)
                smp = np.ascontiguousarray(smp.astype(self.dtype))
                keys, counts = np.unique(smp.view(np.dtype((np.void, smp.dtype.itemsize * p3.STENCIL))).ravel(),
                                         return_counts=True)
                uni = np.frombuffer(keys[np.argmax(counts)].tobytes(), dtype=self.dtype).copy()
                self.uni_device_equals_reference[k] = bool(uni.tobytes() == np.asarray(st["uni"]).tobytes())
                t.poisson_set(f"uni{k}", uni)
                t.set_block_uni(k, uni)

    # ---------------------------------------------------------------- state

    def set_state(self, u, phi=None, xc=None, q=None, q_prev=None, theta=None, t: float = 0.0,
                  step: int = 0) -> None:
        """Velocity (filled), the reference's potential (``2 phi2``) and the bodies' state: ``q`` (K unknowns, zero by
        default), ``xc`` the sphere centres (one triple for one body, or one per body; default the specs'),
        ``theta`` the hinge angles (default the specs')."""
        for d in range(3):
            self.s.set(f"u{d}", np.ascontiguousarray(np.asarray(u[d], dtype=np.float64)))
        x2 = np.zeros(self.shape) if phi is None else 0.5 * np.asarray(phi, dtype=np.float64)
        self.s.set("x2", np.ascontiguousarray(x2))
        self.s.set_time(float(t), int(step))
        self.s.refresh()
        n = len(self.specs)
        if xc is None:
            xc = [s.get("xc", (0.0, 0.0, 0.0)) for s in self.specs]
        elif n == 1 and np.ndim(xc) == 1:
            xc = [xc]
        theta = [s.get("angle", 0.0) for s in self.specs] if theta is None else list(theta)
        xc = [tuple(c) for c in xc]
        q = [0.0] * self.K if q is None else [float(v) for v in q]
        qp = q if q_prev is None else [float(v) for v in q_prev]
        self.s.set_body(q, qp, [float(v) for c in xc for v in c], [float(v) for v in theta], float(t), int(step))

    def state(self):
        u = tuple(np.asarray(self.s.get_f64(f"u{d}", list(self.shape))) for d in range(3))
        return u, 2.0 * np.asarray(self.s.get_f64("x2", list(self.shape)))

    def body(self) -> dict:
        b = np.asarray(self.s.body(), dtype=np.float64)
        K, n = self.K, len(self.specs)
        o = 0
        q = b[o:o + K]; o += K
        qp = b[o:o + K]; o += K
        xc = b[o:o + 3 * n].reshape(n, 3); o += 3 * n
        th = b[o:o + n]; o += n
        t, step = float(b[o]), int(b[o + 1]); o += 2
        force = b[o:o + K]; o += K
        stop = b[o:o + K]; o += K
        side = b[o:o + K].astype(int)
        return {"q": q, "q_prev": qp, "xc": xc[0] if n == 1 else xc, "theta": th, "t": t, "step": step,
                "force": force, "stop": stop, "side": side}

    @property
    def controls(self) -> dict:
        """The control inputs this step takes, name -> shape (:mod:`fluidcraft.ref.control`)."""
        out = {"force": (self.K,)}
        if getattr(self, "_inflow", (0,))[0] in (1, 2):
            out["inflow"] = ()
        return out

    def set_inflow(self, g) -> None:
        """The inflow control, as :meth:`fluidcraft.cuda.step3d.Flow3D.set_inflow` (a tabulated inflow is needed)."""
        factor, kf, cap = getattr(self, "_inflow", (0, 1, 0))
        if factor not in (1, 2):
            raise RuntimeError("set_inflow: build with inflow_factor and factor_steps >= 1")
        self.s.set("factors", c3.inflow_rows(g, kf, cap))

    def set_control(self, force) -> None:
        """The control (:mod:`fluidcraft.ref.control`): a generalized force over rho_f per unknown (``K`` entries in
        body order: six for a sphere, the torque about the axis for a hinged box), added to the bodies' own external
        force from the next step on, until it is set again. The device keeps it with the bodies' state, so a
        float64 step redone after a stall (``mg_dtype="auto"``) sees it too. Zero gives the step without control
        bit for bit (``ext + 0``). A later :meth:`restore` brings back the control of the snapshot."""
        self.s.set_control(_control_vector(force, self.K))

    def positions(self):
        b = self.body()
        xc = np.atleast_2d(b["xc"])
        return [tuple(xc[i]) if s["shape"] == 0 else (None if s["shape"] == 2 else float(b["theta"][i]))
                for i, s in enumerate(self.specs)]

    def clear(self) -> float:
        """The clearance of the bodies' bands from the bounded sides now, in cells (:func:`clearance_of`)."""
        return clearance_of(self.grid, self.specs, self.positions(), self.eps_cells)

    def advance(self, nsteps: int) -> None:
        if not self.auto:
            if self.cg.solves is None:
                self.cg.prime()
            self.s.advance(int(nsteps))
            self.cg.check(int(self.body()["step"]) - int(nsteps), int(nsteps))
            return
        # M-L0: step by step; the state before each step aside; a stalled step done again in float64
        n = 2 * (1 + self.K)
        for _ in range(int(nsteps)):
            self.s.snapshot()
            self.s.advance(1)
            r = self.s.last_solves()
            stalled = [i for i in range(n) if r[i] >= self.stall_iters and r[n + i] > self.tol]
            if stalled:
                self._fall_back(stalled, r)

    def _twin_of(self):
        if self._twin is None:
            kw = dict(self._ctor)
            kw["mg_dtype"] = np.float64
            self._twin = Rigid3D(self.grid, self.nu, self.dt, self.bc, _hier=self.hier, **kw)
        return self._twin

    def _fall_back(self, stalled, r) -> None:
        n = 1 + self.K
        self.s.restore()
        tw = self._twin_of()
        tw.s.copy_state_from(self.s)
        if tw.cg.solves is None:
            tw.cg.prime()
        tw.s.advance(1)
        # M-CG: the float64 step's solves (layers 2, 3); on layer 3 this object keeps the state before the step
        self.cg.events.extend(tw.cg.check(int(self.body()["step"]), 1, state_valid=True))
        r64 = tw.s.last_solves()
        self.s.copy_state_from(tw.s)
        rec = {"step": int(self.body()["step"]), "solves": [(i // n + 1, i % n) for i in stalled],
               "iters_fp32": [int(v) for v in r[:2 * n]], "iters_fp64": [int(v) for v in r64[:2 * n]]}
        self.fallbacks.append(rec)
        c3._log.warning("Rigid3D: the float32 V-cycle stalled (%s); the step was done again in float64", rec)

    def block_counts(self) -> list:
        """Per coarse level, the blocks the last rebuild stored (None for a level not stored by blocks); M2a."""
        c = list(self.s.block_counts())[: len(self.hier["shapes"])]
        return [None if v < 0 else int(v) for v in c]

    def history(self, n: int) -> dict:
        w = self.s.history_width()
        rows = np.asarray(self.s.history(int(n)), dtype=np.float64).reshape(-1, w)
        K, nb = self.K, len(self.specs)
        o = 1
        out = {"t": rows[:, 0]}
        for key in ("q", "force", "stop", "side", "q_prev"):
            out[key] = rows[:, o:o + K]
            o += KK
        out["xc"] = rows[:, o:o + 3 * NBMAX].reshape(-1, NBMAX, 3)[:, :nb]
        o += 3 * NBMAX
        out["theta"] = rows[:, o:o + NBMAX][:, :nb]
        o += NBMAX
        it = rows[:, o:o + 2 * (1 + KK)].reshape(-1, 2, 1 + KK)
        o += 2 * (1 + KK)
        rr = rows[:, o:o + 2 * (1 + KK)].reshape(-1, 2, 1 + KK)
        out["iters"] = it[:, :, :1 + K].astype(np.int64)
        out["relres"] = rr[:, :, :1 + K]
        return out

    def recipe(self) -> list[str]:
        return list(self.s.recipe())


class _Part0:
    """Calls on partition 0 of a RigidGroup with its device made current first (the record, the body state)."""

    def __init__(self, g):
        self._g = g

    def __getattr__(self, name):
        fn = getattr(self._g.part(0), name)

        def call(*a, **k):
            self._g.select(0)
            return fn(*a, **k)

        return call


class RigidGroup3D(Rigid3D):
    """:class:`Rigid3D` split into ``parts`` slabs along axis 0 and stepped as one by ``_fluidcraft_step3d.RigidGroup``
    (loopback on the current GPU, or with ``devices`` one partition per
    GPU). The configuration, hierarchy and uploads are those of :class:`Rigid3D` for the whole grid; each partition
    gets its local planes of the fields with an axis 0 (own planes, then the halo planes above and below) and the coarse
    levels whole. With the same ``lz`` and ``plz`` the step equals :class:`Rigid3D`'s bit for bit (criteria R3, R4).
    ``mg_dtype`` must be explicit (no ``"auto"`` fallback on partitions yet); ``host`` is not supported."""

    def __init__(self, grid: Grid, nu: float, dt: float, bc, parts: int, *, devices=None, lz: int = 32,
                 mg_dtype=np.float64, **kw):
        from .poisson3d import HALO, local_planes, partition_planes

        if isinstance(mg_dtype, str):
            raise NotImplementedError("RigidGroup3D: an explicit mg_dtype (no 'auto' fallback on partitions yet)")
        if kw.get("host"):
            raise NotImplementedError("RigidGroup3D: host = False")
        kw.pop("plz", None)
        ext = self._setup(grid, nu, dt, bc, mg_dtype=mg_dtype, lz=int(lz), plz=int(lz), **kw)
        n0 = self.shape[0]
        self.halo = HALO
        self.slabs = partition_planes(n0, int(parts), int(lz))
        self.index = [local_planes(n0, s0, o, self.halo) for s0, o in self.slabs]
        has_outflow = any(sd is not None and any(x.kind == "outflow" for x in sd) for sd in self.bc)
        cfgs = []
        for (s0, own) in self.slabs:
            nloc = own + 2 * self.halo
            part = {"part": 1, "p_own": int(own), "p_start": int(s0), "p_halo": self.halo, "p_n0": int(n0)}
            c = dict(self.cfg)
            c["n"] = [nloc, self.shape[1], self.shape[2]]
            c.update(part)
            if has_outflow:
                c["side_slab"] = 1
            pc = dict(self.cfg["poisson"])
            pc["n"] = [nloc, self.shape[1], self.shape[2]]
            pc["lshape"] = [list(v) for v in pc["lshape"]]
            pc["lshape"][0] = [nloc, self.shape[1], self.shape[2]]
            pc.update(part)
            pc["p_la"] = 1
            c["poisson"] = pc
            cfgs.append(c)
        self.cfgs = cfgs
        self.devices = [] if devices is None else [int(d) for d in devices]
        self.g = ext.RigidGroup(cfgs, [self.body_cfg] * len(cfgs), self.devices)
        for i, idx in enumerate(self.index):
            self.g.select(i)
            self._upload(self.g.part(i), idx)
        self.g.prepare()
        self.s = _Part0(self.g)

    def set_state(self, u, phi=None, xc=None, q=None, q_prev=None, theta=None, t: float = 0.0,
                  step: int = 0) -> None:
        x2 = np.zeros(self.shape) if phi is None else 0.5 * np.asarray(phi, dtype=np.float64)
        n = len(self.specs)
        if xc is None:
            xc = [s.get("xc", (0.0, 0.0, 0.0)) for s in self.specs]
        elif n == 1 and np.ndim(xc) == 1:
            xc = [xc]
        theta = [s.get("angle", 0.0) for s in self.specs] if theta is None else list(theta)
        xc = [tuple(c) for c in xc]
        q = [0.0] * self.K if q is None else [float(v) for v in q]
        qp = q if q_prev is None else [float(v) for v in q_prev]
        for i, idx in enumerate(self.index):
            self.g.select(i)
            r = self.g.part(i)
            for d in range(3):
                r.set(f"u{d}", np.ascontiguousarray(np.asarray(u[d], dtype=np.float64)[idx]))
            r.set("x2", np.ascontiguousarray(x2[idx]))
            r.set_time(float(t), int(step))
            r.refresh()
            r.set_body(q, qp, [float(v) for c in xc for v in c], [float(v) for v in theta], float(t), int(step))

    def _gather(self, name):
        out = []
        for i, (s0, own) in enumerate(self.slabs):
            self.g.select(i)
            loc = self.g.part(i).get_f64(name, [own + 2 * self.halo, self.shape[1], self.shape[2]])
            out.append(np.asarray(loc)[:own])
        return np.concatenate(out, axis=0)

    def state(self):
        u = tuple(self._gather(f"u{d}") for d in range(3))
        return u, 2.0 * self._gather("x2")

    def set_inflow(self, g) -> None:
        """As :meth:`Rigid3D.set_inflow`, on every partition."""
        factor, kf, cap = getattr(self, "_inflow", (0, 1, 0))
        if factor not in (1, 2):
            raise RuntimeError("set_inflow: build with inflow_factor and factor_steps >= 1")
        rows = c3.inflow_rows(g, kf, cap)
        for i in range(len(self.slabs)):
            self.g.select(i)
            self.g.part(i).set("factors", rows)

    def set_control(self, force) -> None:
        """As :meth:`Rigid3D.set_control`, on every partition (each keeps the bodies' state)."""
        f = _control_vector(force, self.K)
        for i in range(len(self.slabs)):
            self.g.select(i)
            self.g.part(i).set_control(f)

    def bodies_all(self) -> list:
        """Every partition's body state (the same on all of them)."""
        out = []
        for i in range(len(self.slabs)):
            self.g.select(i)
            out.append(list(self.g.part(i).body()))
        return out

    def histories_raw(self, n: int) -> list:
        """Every partition's record rows (the same on all of them)."""
        out = []
        for i in range(len(self.slabs)):
            self.g.select(i)
            out.append(list(self.g.part(i).history(int(n))))
        return out

    def advance(self, nsteps: int) -> None:
        self.g.advance(int(nsteps))
