"""The temperature step on the 3D CUDA step (``cuda/step3d``, the temperature module).

The step is H1's moved onto the 3D step: the extension is
``_fluidcraft_step3d`` (class ``Heat``, the temperature-only configuration of the 3D step), whose interface is
that of H1's ``_fluidcraft_heat3d.Solver``.

:class:`Heat3D` is the device counterpart of :func:`fluidcraft.ref.heat.make_stages` without flow
(``u = None``, conduction only): the coefficients, the ghost-fill tables and, for implicit
conduction, the system ``C / (gamma dt) - L`` with its multigrid hierarchy are built here by the
reference functions and uploaded once; a step is one CUDA graph (fill, first stage, solve, fill,
second stage, solve) whose state stays on the device. :func:`solve_steady` is the device
counterpart of :func:`fluidcraft.ref.heat.solve_steady` (one shift-mode solve of ``cuda/poisson3d``).

Restrictions of the solve (``cuda/poisson3d``): axes 1 and 2 multiples of 32, the fine level halves every
direction, a bounded direction has dead first and last layers (its ghost cells).

Convection and coupling (step3d H1): ``velocity`` (a frozen face field, or the pair of stage velocities) gives
the temperature-only step of :func:`fluidcraft.ref.heat.make_stages` with ``u0``, ``u1``; ``flow`` (a
:class:`fluidcraft.cuda.step3d.Flow3D` built with ``prepare=False``) puts the temperature into the flow's recipe,
so that one CUDA graph per step is :func:`fluidcraft.ref.buoyancy.make_step` (``buoyancy``: the Boussinesq force of
:func:`fluidcraft.ref.buoyancy.face_force` through the flow's force fields, ``force="fields"``) or, without
buoyancy, the flow step followed by the temperature (a passive scalar). The flow's ``advance`` then steps both.
"""

from __future__ import annotations

import functools
import importlib

import jax.numpy as jnp
import numpy as np

from .. import capacity
from .. import _backend
from ..ref import heat
from . import helmholtz3d as h3


@functools.cache
def extension():
    """The module ``_fluidcraft_step3d``, or ``None`` when it is not built."""
    if _backend.reference_forced():
        return None
    try:
        return importlib.import_module("_fluidcraft_step3d")
    except ImportError:
        return None


def _np(a, dtype=np.float64):
    return np.ascontiguousarray(np.asarray(a, dtype=dtype))


def fill_tables(grid, bc, kf: float):
    """Per bounded direction: ``(add, sign, shift, layers)`` of :func:`fluidcraft.ref.heat.make_fill`.

    ``add`` and ``sign`` are ``[side][layer][plane]`` (the plane of the other two axes in order),
    ``shift[side][layer]`` the offset from a ghost cell to its mirror. The arithmetic of ``add`` is
    that of ``make_fill``.
    """
    bc = heat._check(grid, bc)
    out = {}
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        g = grid.ghost[d]
        layers = min(g, 2)
        plane_shape = tuple(n for e, n in enumerate(grid.shape) if e != d)
        add = np.zeros((2, 2) + plane_shape)
        sign = np.ones((2, 2) + plane_shape)
        shift = [[0, 0], [0, 0]]
        for s, side in enumerate(sides):
            v = np.take(heat._plane_values(grid, d, s, side.value), 0, axis=d)
            part = np.take(heat.side_part(grid, d, s, side), 0, axis=d) if side.kind == "dirichlet" else None
            for j in range(1, layers + 1):
                if side.kind == "outflow":
                    sh, a, sg = j, np.zeros(plane_shape), np.ones(plane_shape)
                elif side.kind == "flux":
                    sh, a, sg = 2 * j - 1, np.broadcast_to((2 * j - 1) * grid.h / kf * v, plane_shape), \
                        np.ones(plane_shape)
                else:
                    sh, a, sg = 2 * j - 1, np.broadcast_to(2.0 * v, plane_shape), -np.ones(plane_shape)
                    if side.where is not None:  # the rest of the side is adiabatic
                        a = np.where(part, a, 0.0)
                        sg = np.where(part, sg, 1.0)
                add[s, j - 1] = a
                sign[s, j - 1] = sg
                shift[s][j - 1] = sh
        out[d] = (add, sign, shift, layers)
    return out


SCHEME_CODE = {"central": 0, "quick": 1, "upwind1": 3}


def face_code(scheme, courant=None):
    """``(code, lo, hi)`` of a face scheme of :func:`fluidcraft.ref.heat.face_scheme` for the device: 0 central, 1 quick,
    3 first-order upwind, 2 the limited QUICK with ``lo = 1 + beta``, ``hi = beta`` (as ``make_face_quick_limited``)."""
    if scheme in SCHEME_CODE:
        return SCHEME_CODE[scheme], 2.0, 1.0
    if scheme == "limited":
        beta = heat.limiter_bound(courant)
    elif scheme == "quick_limited":
        beta = 9.0
    elif isinstance(scheme, str) and scheme.startswith("quick_limited:"):
        beta = float(scheme.split(":", 1)[1])
    else:
        raise ValueError(f"the device has no face scheme {scheme!r}")
    return 2, 1.0 + beta, beta


def prepare_parts(grid, bc, th, dt: float) -> dict:
    """The implicit system of :func:`fluidcraft.ref.heat.make_stages` prepared for the device and its hierarchy.

    ``{"mu", "shift", "live", "hier", "b0"}``; ``shift = C / (gamma dt) + link`` as ``make_stages``.
    """
    op = heat.make_operators(grid, bc, th)
    mu, link, b0 = heat.linear_parts(grid, th, op["conduct"])
    shift = th.cap / (heat.GAMMA * dt) + link
    pmu, pshift, plive = h3.prepare_system(mu, shift, th.free, float(grid.h))
    h3.check_bounded(plive, grid.periodic)
    hier = h3.hierarchy3d_helmholtz(pmu, pshift, plive, float(grid.h), grid.periodic)
    return {"mu": pmu, "shift": pshift, "live": plive, "hier": hier, "b0": np.asarray(b0, dtype=np.float64)}


class Heat3D:
    """``step(count)`` of :func:`fluidcraft.ref.heat.make_stages` (``u = None``) on the device.

    ``source_control`` (default False) keeps a heat source on the device even where ``th.source`` is zero, so
    :meth:`set_source` can set the heating of every step from outside.

    ``conduction`` is ``"implicit"`` (two shift-mode solves per step, ``mg_dtype`` the V-cycle
    precision) or ``"explicit"`` (refused beyond :func:`fluidcraft.ref.heat.explicit_limit`, as the
    reference). ``set_state(T)`` uploads a temperature (the held cells set), ``state()`` reads it,
    ``history()`` gives per step the iterations and the squared scaled norms of the two solves.

    ``tiles`` and ``phase`` choose how the solve stores its coarse levels and fine tile planes
    (:class:`fluidcraft.cuda.helmholtz3d.Helmholtz3D`); both only change data movement
    (the same numbers per cell). ``False, False`` is H1's layout.

    Convection (``scheme``, ``courant`` as :func:`fluidcraft.ref.heat.make_stages`; implicit conduction only):
    ``velocity`` is a frozen face field (three arrays, both stages) or ``(u0, u1)``; ``flow`` a
    :class:`fluidcraft.cuda.step3d.Flow3D` on the same grid, not yet prepared: the temperature joins its recipe
    (scalar stage 1 reads the flow's state, stage 2 its first-stage velocity) and both are prepared here;
    ``buoyancy = (gravity, beta, t_ref)`` writes :func:`fluidcraft.ref.buoyancy.face_force` of the stage
    temperature into the flow's force fields (the flow needs ``force="fields"``).
    """

    def _setup(self, grid, bc, th, dt: float, conduction: str = "implicit", tol: float = 1e-10,
                 maxiter: int = 200, mg_dtype=np.float64, lz: int = 0, hist: int = 1024, prepared=None,
                 tiles: bool = True, phase: bool = True, velocity=None, flow=None, scheme="limited",
                 courant=None, buoyancy=None, source_control: bool = False):
        ext = extension()
        if ext is None:
            raise RuntimeError("the CUDA extension _fluidcraft_step3d is not built (FLUIDCRAFT_WITH_STEP3D=ON)")
        if grid.ndim != 3:
            raise NotImplementedError("the CUDA temperature step is 3D")
        if conduction not in ("implicit", "explicit"):
            raise ValueError(f"conduction must be implicit or explicit, got {conduction!r}")
        self.grid, self.bc, self.th = grid, heat._check(grid, bc), th
        self.dt = float(dt)
        self.implicit = conduction == "implicit"
        self.shape = tuple(grid.shape)
        h = float(grid.h)
        g = heat.GAMMA
        dt = self.dt
        consts = [dt, (1.0 - g) * dt, g * dt, 0.5 * dt, 0.5 - g]
        source = np.asarray(th.source, dtype=np.float64)
        has_source = bool(np.any(source != 0.0)) or bool(source_control)
        self.held = np.asarray(th.held, dtype=bool)
        self.value = np.asarray(th.value, dtype=np.float64)
        free = np.asarray(th.free, dtype=bool)
        pcfg = None
        b0 = None
        self.store = None
        if self.implicit:
            if prepared is not None:
                # the system and hierarchy of prepare_parts, built earlier for the same grid, coefficients and dt
                self.mu, self.shift, self.live, self.hier = (prepared[k] for k in ("mu", "shift", "live", "hier"))
                b0 = prepared["b0"]
            else:
                self.mu, self.shift, self.live, self.hier, b0 = prepare_parts(grid, bc, th, dt).values()
                b0 = np.asarray(b0, dtype=np.float64)
            self.store = h3.coarse_store(self.hier, np.dtype(mg_dtype), tiles)
            ph = h3.phase_constants(self.mu, h * h * self.shift, self.live) if phase else None
            pcfg = h3.p3d_config(self.shape, h, self.hier, mg_dtype, tol, maxiter, lz, 0, grid.periodic,
                                 self.store, ph)
        else:
            limit = heat.explicit_limit(grid, th)
            if dt > limit * (1.0 + 1e-12):
                raise ValueError(f"explicit conduction needs dt <= {limit:.3e}, got {dt:.3e}")
        has_b0 = b0 is not None and bool(np.any(b0 != 0.0))
        if velocity is not None and flow is not None:
            raise ValueError("give velocity (temperature-only) or flow (coupled), not both")
        if buoyancy is not None and flow is None:
            raise ValueError("buoyancy needs a coupled flow")
        advect = velocity is not None or flow is not None
        if advect and not self.implicit:
            raise NotImplementedError("convection on the device needs implicit conduction")
        frozen = 0
        if velocity is not None:
            velocity = tuple(velocity)
            frozen = int(len(velocity) == 3)
            if not frozen and len(velocity) != 2:
                raise ValueError("velocity: three face arrays (frozen) or the pair (u0, u1)")
        if flow is not None:
            if tuple(flow.shape) != self.shape:
                raise ValueError("the flow's stored grid differs")
            if flow.prepared:
                raise ValueError("the flow must be built with prepare=False")
        tables = fill_tables(grid, bc, float(th.kf))
        shifts = [0] * 12
        layers = [0, 0, 0]
        for d, (_, _, sh, ly) in tables.items():
            layers[d] = ly
            for s in range(2):
                for j in range(2):
                    shifts[(d * 2 + s) * 2 + j] = sh[s][j]
        cfg = {"n": list(self.shape), "h": h, "periodic": [int(p) for p in grid.periodic],
               "ghost": [int(x) for x in grid.ghost], "layers": layers, "implicit": int(self.implicit),
               "dt": dt, "c": consts, "has_source": int(has_source), "has_b0": int(has_b0), "hist": int(hist),
               "shift": shifts}
        if advect:
            code, lo, hi = face_code(scheme, courant)
            cfg.update({"advect": 1, "frozen": frozen, "scheme": code, "face_lo": float(lo), "face_hi": float(hi),
                        "cf": float(th.cf)})
        if buoyancy is not None:
            gravity, beta, t_ref = buoyancy
            if len(gravity) != 3:
                raise ValueError("gravity needs one entry per direction")
            cfg.update({"buoyancy": 1, "bg": [-float(beta) * float(gd) for gd in gravity], "t_ref": float(t_ref)})
        self.cfg, self.pcfg = cfg, pcfg
        self._source, self._has_source, self._b0, self._has_b0 = source, has_source, b0, has_b0
        self._free, self._tables, self._velocity, self._flow = free, tables, velocity, flow
        return ext

    def __init__(self, grid, bc, th, dt: float, conduction: str = "implicit", tol: float = 1e-10,
                 maxiter: int = 200, mg_dtype=np.float64, lz: int = 0, hist: int = 1024, prepared=None,
                 tiles: bool = True, phase: bool = True, velocity=None, flow=None, scheme="limited",
                 courant=None, buoyancy=None, source_control: bool = False):
        ext = self._setup(grid, bc, th, dt, conduction, tol, maxiter, mg_dtype, lz, hist, prepared, tiles, phase,
                          velocity, flow, scheme, courant, buoyancy, source_control)
        cfg, pcfg = self.cfg, self.pcfg
        source, has_source, b0, has_b0 = self._source, self._has_source, self._b0, self._has_b0
        free, tables = self._free, self._tables
        h = float(grid.h)
        capacity.require_shape(grid.shape, "heat3d", mg_dtype)
        self.s = ext.Heat(cfg, pcfg)
        for d in range(3):
            self.s.set(f"k{d}", _np(th.kappa[d]))
        self.s.set("cap", _np(th.cap))
        if has_source:
            self.s.set("src", _np(source))
        if has_b0:
            self.s.set("b0", _np(b0))
        self.s.set("free", _np(free, np.uint8))
        self.s.set("held", _np(self.held, np.uint8))
        for d, (add, sign, _, _) in tables.items():
            self.s.set(f"fadd{d}", _np(add))
            self.s.set(f"fsign{d}", _np(sign))
        if self.implicit:
            h3.upload(self.s.pset, self.mu, self.shift, self.live, h, self.hier, mg_dtype, self.store)
        if velocity is not None:
            self.set_velocity(velocity)
        self.flow = flow
        if flow is not None:
            self.s.couple(flow.s)
        self.s.prepare()
        if flow is not None:
            flow.prepare()
        self.set_state(np.zeros(self.shape))

    def set_velocity(self, velocity) -> None:
        """The temperature-only velocities: three face arrays (frozen) or ``(u0, u1)``."""
        velocity = tuple(velocity)
        pairs = [("ua", velocity)] if len(velocity) == 3 else [("ua", velocity[0]), ("ub", velocity[1])]
        for name, u in pairs:
            for d in range(3):
                self.s.set(f"{name}{d}", _np(u[d]))

    @property
    def controls(self) -> dict:
        """The control inputs this step takes, name -> shape (:mod:`fluidcraft.ref.control`)."""
        return {"source": ()} if self._has_source else {}

    def set_source(self, q) -> None:
        """The heating control (:mod:`fluidcraft.ref.control`): the heat source of the next steps is ``th.source +
        q`` on the free cells (``q`` a scalar or a cell field, per volume), until it is set again; the reference step
        takes the same sum with ``control={"source": q}``. Needs a source on the device: a nonzero ``th.source`` or
        ``source_control=True``."""
        if not self._has_source:
            raise RuntimeError("set_source: build the step with source_control=True (or a nonzero th.source)")
        q = np.asarray(q, dtype=np.float64)
        if q.shape not in ((), self.shape):
            raise ValueError(f"set_source: a scalar or a field of shape {self.shape}, got {q.shape}")
        # the free cells only, the sum of the reference step: th.source + where(free, q, 0)
        total = np.asarray(self.th.source, dtype=np.float64) + np.where(self._free, q, 0.0)
        self.s.set("src", _np(total))

    @property
    def cells(self) -> int:
        return int(np.prod(self.shape))

    def hold(self, t) -> np.ndarray:
        return np.where(self.held, self.value, np.asarray(t, dtype=np.float64))

    def set_state(self, t) -> None:
        self.s.set("T", _np(self.hold(t)))
        self.s.reset_history()

    def state(self) -> np.ndarray:
        return self.s.get_f64("T", list(self.shape))

    def step(self, count: int = 1) -> None:
        self.s.step(int(count))

    def history(self) -> np.ndarray:
        """``(steps, 6)``: iterations, r.r, b.b of the first and of the second solve per step."""
        return np.asarray(self.s.history()).reshape(-1, 6)

    # ------------------------------------------------------------------ single operators (HC-0 (b))

    def op_fill(self, t) -> np.ndarray:
        self.s.set("Y", _np(t))
        self.s.op_fill("Y")
        return self.s.get_f64("Y", list(self.shape))

    def op_conduct(self, t, residual: bool = False) -> np.ndarray:
        """``conduct(t)`` (or ``residual(t, None)``) of ``heat.make_operators``: hold, fill, operator."""
        self.s.set("Y", _np(self.hold(t)))
        self.s.op_fill("Y")
        (self.s.op_residual if residual else self.s.op_conduct)("Y", "scratch")
        return self.s.get_f64("scratch", list(self.shape))

    def op_explicit(self, t) -> np.ndarray:
        """``explicit(t, u)`` of ``heat.make_operators`` with the stage-1 velocity: hold, fill, operator."""
        self.s.set("Y", _np(self.hold(t)))
        self.s.op_fill("Y")
        self.s.op_explicit("Y", "scratch")
        return self.s.get_f64("scratch", list(self.shape))

    def diagnostics(self, mask=None) -> dict:
        """Heat rates of the held cells in ``mask`` and outside it, extrema and energy over the free cells."""
        m = np.zeros(self.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self.s.set("dmask", _np(m, np.uint8))
        qa, qb, lo, hi, e = self.s.diagnostics()
        return {"heat_rate_mask": qa, "heat_rate_rest": qb, "t_min": lo, "t_max": hi, "energy": e}


def solve_steady(grid, bc, th, tol: float = 1e-10, maxiter: int = 500, x0=None, mg_dtype=np.float64):
    """Steady conduction by one device solve, as :func:`fluidcraft.ref.heat.solve_steady`: ``(T, iterations, residual)``."""
    op = heat.make_operators(grid, bc, th)
    mu, link, b0 = heat.linear_parts(grid, th, op["conduct"])
    dev = h3.Helmholtz3D(mu, link, th.free, grid.h, mg_dtype=mg_dtype, tol=tol, maxiter=maxiter,
                         periodic=grid.periodic)
    start = np.asarray(jnp.where(th.held, th.value, jnp.zeros(grid.shape) if x0 is None else x0))
    x, k, rel = dev.solve(np.asarray(b0 + th.source), start)
    return np.where(np.asarray(th.free), x, start), k, rel

