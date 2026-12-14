"""Python side of a deforming body on the bounded flow of the 3D step (``cuda/step3d``, ``Deform`` of the extension
``_fluidcraft_step3d``; heart stage L2).

The step is :func:`fluidcraft.ref.prescribed_deforming.make_deforming_step`: the bounded step of :mod:`fluidcraft.ref.boundary` with
``outflow="balance"`` and ``prescribed="kept"``, both stages immersed with the body measured at the step's end. The
geometry of each step (mu0, mu1 n and the body velocity on the faces, the divergence source sigma at the cell centres)
is computed here by the reference's own function (:func:`fluidcraft.ref.prescribed_deforming.measure`, compiled once by JAX on the
same GPU) and uploaded before the step: the device's geometry is the reference's bit for
bit. On the device every step rebuilds the Poisson weights and the multigrid hierarchy, mixes, corrects the outflow by
the balance of the live cells and solves, all inside one CUDA graph.

The device keeps ``x2 = phi2``; the reference's state holds ``phi = 2 phi2``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .. import capacity
from ..ref import boundary as bd
from ..ref import prescribed_deforming as dfm
from ..ref.grid import Grid
from . import step3d as c3
from . import poisson3d as p3
from .schemes import scheme_code


class Deform3D:
    """A deforming body (a part of :mod:`fluidcraft.ref.prescribed_deforming`) in a bounded flow on the GPU.

    ``grid``, ``nu``, ``dt``, ``bc``, ``convection``, ``tol``, ``maxiter``, ``mg_dtype``, ``host``, ``lz``, ``plz``: as
    :class:`fluidcraft.cuda.step3d.Flow3D` (fixed step, reference warm start, production buffers; at least one outflow
    side). ``body``: ``part(points, t)``; ``eps_cells``: the BDIM half width in cells; ``t0``: the time whose
    geometry sets the hierarchy's shape. ``device_copy``: copy the geometry from JAX's device buffers (True) or through
    the host (False, default).
    """

    def __init__(self, grid: Grid, nu: float, dt: float, bc, body, *, eps_cells: float = 1.0, convection=None,
                 tol: float = 1e-10, maxiter: int = 500, mg_dtype=np.float64, host: bool = False, lz: int = 0,
                 plz: int = 0, hist_cap: int = 65536, t0: float = 0.0, device_copy: bool = False, cg_mode=None,
                 _cg=None):
        ext = c3.extension()
        if ext is None or not hasattr(ext, "Deform"):
            raise RuntimeError(c3.unavailable_reason())
        if grid.ndim != 3 or all(grid.periodic):
            raise ValueError("a bounded 3D grid")
        bc = bd._check(grid, bc)
        self.grid, self.bc, self.body = grid, bc, body
        self.shape = tuple(grid.shape)
        # the CG tolerance mode: "verify" or "compute" sets tol and the layer-2
        # acceptance factor; None keeps tol as given (acceptance 100 tol), as before
        self._cgm = None if cg_mode is None else c3.cg_mode_of(cg_mode)
        if self._cgm is not None:
            tol = self._cgm["tol"]
        self.cg_mode = "explicit" if self._cgm is None else self._cgm["mode"]
        self.h, self.nu, self.dt, self.tol = float(grid.h), float(nu), float(dt), float(tol)
        self.eps_cells = float(eps_cells)
        self.dtype = np.dtype(mg_dtype)
        self.device_copy = bool(device_copy)
        self._measure = jax.jit(lambda t: dfm.measure(grid, body, t, self.eps_cells))
        self._measure_rated = jax.jit(lambda t, r: dfm.measure(grid, body, t, self.eps_cells, r))
        imm = self._measure(jnp.asarray(float(t0)))
        mu = tuple(np.ascontiguousarray(np.asarray(m, dtype=np.float64)) for m in bd.poisson_weights(imm, grid))
        self.hier = p3.hierarchy3d(mu, self.h, "window", grid.periodic)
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
        kinds = [[-1, -1] for _ in range(3)]
        speeds = [[0.0, 0.0] for _ in range(3)]
        backflow = [[0, 0] for _ in range(3)]
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                if side.kind == "inflow" and isinstance(side.velocity, tuple):
                    raise NotImplementedError("Deform3D: inflow profiles")
                kinds[d][s] = c3.KIND[side.kind]
                speeds[d][s] = float(side.speed or 0.0)
                backflow[d][s] = int(bool(getattr(side, "backflow", False)))
        if not any(k == 3 for row in kinds for k in row):
            raise ValueError("Deform3D: the balance correction needs an outflow side")
        cfg = {"n": list(self.shape), "h": self.h, "nu": self.nu, "policy": 0, "coef": 1.0, "dt": self.dt,
               "scheme": scheme_code(convection), "tol": self.tol, "lz": int(lz), "hist_cap": int(hist_cap), "warm": 0,
               "buffers": 0, "host": int(bool(host)), "periodic": [int(p) for p in grid.periodic],
               "ghost": [int(g) for g in grid.ghost], "side_kind": kinds, "side_speed": speeds,
               "side_backflow": backflow, "side_profiles": [[0, 0]] * 3, "factor": 0, "factor_k": 1,
               "factor_cap": 0, "factor_nk": 0, "outflow_live": 3, "outflow_area": 1.0,
               "moving": 1, "sigma": 1, "poisson": pcfg}
        self.cfg = cfg
        capacity.require_shape(grid.shape, "deform3d", np.float64)
        self.s = ext.Deform(cfg, {"hist_cap": int(hist_cap)})
        # M-CG: the pressure solves' stagnation log (float64 cycle); no snapshot
        # here, so after a layer-3 stop the state is not usable
        self.cg = c3.CGWatch("Deform3D", self.s.cg_log)
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(self.dtype))
        for d in range(3):
            self.s.poisson_set(f"w{d}", mu[d])
        for k in range(1, nlev - 1):
            lev = self.hier["coarse"][k]
            if lev["win"].size:
                self.s.poisson_set(f"coef{k}", cast(lev["win"].reshape((p3.STENCIL,) + lev["win"].shape[3:])))
                self.s.poisson_set(f"diag{k}", cast(lev["diag"]))
                self.s.poisson_set(f"live{k}", cast(lev["live"]))
            self.s.poisson_set(f"uni{k}", cast(np.asarray(lev["uni"]).reshape(p3.STENCIL)))
        self.s.poisson_set("inv", cast(self.hier["inverse"]))
        self.s.poisson_set("null", cast(self.hier["null"]))
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                for e, plane in enumerate(c3.side_planes(grid, side, d, s)):
                    if plane is not None:
                        self.s.set(f"side_d{d}_s{s}_c{e}", plane)
        self.s.prepare()
        self.t = float(t0)
        self.imm = None

    # ---------------------------------------------------------------- geometry

    def _put(self, name, a):
        if self.device_copy:
            a = jnp.asarray(a, dtype=jnp.float64)
            a.block_until_ready()
            self.s.set_device(name, int(a.unsafe_buffer_pointer()), int(a.size) * 8)
        else:
            self.s.set(name, np.ascontiguousarray(np.asarray(a, dtype=np.float64)))

    def set_geometry(self, imm) -> None:
        """Uploads the BDIM data of the next step (the reference's immersion at the step's end)."""
        for d in range(3):
            self._put(f"mu0_{d}", imm.mu0[d])
            self._put(f"body{d}", imm.body[d])
            for e in range(3):
                self._put(f"mu1n_{d}{e}", imm.mu1n[d][e])
        self._put("sigma", imm.sigma)
        self.imm = imm

    def measure(self, t: float):
        return self._measure(jnp.asarray(float(t)))

    # ---------------------------------------------------------------- control

    @property
    def controls(self) -> dict:
        """The control inputs this step takes, name -> shape (:mod:`fluidcraft.ref.control`)."""
        return {"gait": ()}

    def set_gait(self, rate, state=None) -> None:
        """The gait control (:mod:`fluidcraft.ref.control`, ``gait``): the body's gait state (the second argument of its
        part, the time without this control) runs at ``rate`` (a scalar) from the next step on, until it is set again,
        as the reference's step does with ``control={"gait": rate}``: each step measures :func:`fluidcraft.ref.
        prescribed_deforming.rated` ``(body, rate)`` at the next gait state ``z + dt * rate``. ``state`` sets the gait state now
        (default: the one this control left, or the current time). The time of the run goes on by ``dt``."""
        r = np.asarray(rate, dtype=np.float64)
        if r.shape != ():
            raise ValueError(f"set_gait: the gait of a part is a scalar rate, got shape {r.shape}")
        if state is None:
            state = self._gait_state if self._gait is not None else self.t
        self._gait, self._gait_state = float(r), float(state)

    _gait = None
    _gait_state = None

    # ---------------------------------------------------------------- state

    def set_state(self, u, phi=None, t: float = 0.0, step: int = 0) -> None:
        """Velocity and the reference's potential (``2 phi2``) at time ``t``."""
        for d in range(3):
            self.s.set(f"u{d}", np.ascontiguousarray(np.asarray(u[d], dtype=np.float64)))
        x2 = np.zeros(self.shape) if phi is None else 0.5 * np.asarray(phi, dtype=np.float64)
        self.s.set("x2", np.ascontiguousarray(x2))
        self.s.set_time(float(t), int(step))
        self.s.refresh()
        self.t = float(t)

    def state(self):
        u = tuple(np.asarray(self.s.get_f64(f"u{d}", list(self.shape))) for d in range(3))
        return u, 2.0 * np.asarray(self.s.get_f64("x2", list(self.shape)))

    def advance(self, nsteps: int = 1) -> None:
        """``nsteps`` steps; before each the geometry at its end is measured and uploaded."""
        if self.cg.solves is None:
            self.cg.prime()
        step0 = int(self.s.time_state()[2])
        for _ in range(int(nsteps)):
            if self._gait is None:
                self.set_geometry(self.measure(self.t + self.dt))
            else:
                rate = jnp.asarray(self._gait, dtype=jnp.float64)
                z1 = jnp.asarray(self._gait_state, dtype=jnp.float64) + jnp.float64(self.dt) * rate
                self.set_geometry(self._measure_rated(z1, rate))
                self._gait_state = float(z1)
            self.s.advance(1)
            self.t += self.dt
        self.cg.check(step0, int(nsteps))

    def history(self, n: int) -> dict:
        """The last ``n`` steps: the balance of both stages (module) and the solves (flow)."""
        w = self.s.history_width()
        rows = np.asarray(self.s.history(int(n)), dtype=np.float64).reshape(-1, w)
        out = {"step": rows[:, 0].astype(np.int64)}
        for k in range(2):
            o = 1 + 4 * k
            out[f"excess_before{k + 1}"] = rows[:, o]
            out[f"excess{k + 1}"] = rows[:, o + 1]
            out[f"side{k + 1}"] = rows[:, o + 2]
            out[f"share{k + 1}"] = rows[:, o + 3]
        fl = np.asarray(self.s.flow_history(int(len(rows))), dtype=np.float64).reshape(-1, 8)
        out["t"] = fl[:, 0]
        for k, col in ((1, 2), (2, 5)):
            it, rr, bb = fl[:, col], fl[:, col + 1], fl[:, col + 2]
            out[f"iters{k}"] = it.astype(np.int64)
            out[f"relres{k}"] = np.sqrt(rr) / np.where(bb > 0.0, np.sqrt(bb), 1.0)
        return out

    def recipe(self) -> list[str]:
        return list(self.s.recipe())
