"""Swimmers on the 3D step (``Swim`` of the extension ``_fluidcraft_step3d``).

:class:`Swim3D`: up to four swimmers of :mod:`fluidcraft.ref.swimmer3d` on the 3D step's all-periodic flow, prescribed (``dofs=0``) or free (4 or 6 rigid degrees of freedom per body), with the following
window of :mod:`fluidcraft.ref.fringe`, the work each body does on the fluid (``power``) and the gait control. The
kinematics of the midline (body-frame node positions, tangent angles and their rates, with the recoil correction) come
from :func:`fluidcraft.ref.swimmer3d.kinematics` for every time level of the run and are uploaded as a table.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import capacity
from ..ref import swimmer3d
from ..ref import multigrid as mg
from . import step3d as c3
from . import poisson3d as p3

HALO = mg.GALERKIN_HALO


def level_windows(shape, window):
    """Per level, the widths of the stored window of coefficients (device or any layout).

    The recurrence of :func:`fluidcraft.ref.multigrid.galerkin_levels_window` for a level-0 window
    of ``window`` cells: a halved direction keeps ``ceil(w / 2) + 2 HALO + 1`` cells, and a
    direction whose window comes within 4 cells of the level's size is taken whole.
    """
    shapes, flags = p3.level_shapes(shape)
    widths = [[0, 0, 0]]
    fine_w = [int(w) for w in window]
    for k in range(1, len(shapes)):
        cw = []
        for d in range(3):
            c_w = -(-fine_w[d] // 2) + 2 * HALO + 1 if flags[k - 1][d] else fine_w[d]
            cw.append(shapes[k][d] if c_w + 4 >= shapes[k][d] else c_w)
        widths.append(cw)
        fine_w = cw
    return shapes, flags, widths


def uniform_stencils(shape, h: float, n: int = 8):
    """:func:`fluidcraft.ref.multigrid.uniform_levels` of ``shape`` without forming the whole grid.

    With unit weights every cell of a level holds the same stencil, and a coarse cell's stencil
    is the same elementwise expression of the finer level's values whatever the size of the
    grid. So each level is formed by :func:`fluidcraft.ref.multigrid.galerkin` (with the level's own
    coarsening flags) from the finer level's stencil repeated on ``n`` cells per direction, and
    cell 0 is kept: the same operations as ``uniform_levels`` (the whole-grid form needs 81 GB
    at 1024 x 512 x 256). The benchmark K4G compares the two on its grids.
    """
    _, flags = p3.level_shapes(shape)
    periodic = (True, True, True)

    def build(mu):
        out, coef = [], mg.face_stencil(mu, h)
        for fl in flags[:-1]:
            uni = mg.galerkin(coef, periodic, fl)[(Ellipsis, 0, 0, 0)]
            out.append(uni)
            coef = jnp.broadcast_to(uni[..., None, None, None], uni.shape + (n, n, n))
        return out

    ones = tuple(jnp.ones((n, n, n)) for _ in range(3))
    return [np.asarray(v, dtype=np.float64) for v in jax.jit(build)(ones)]


def kinematics_table(sw: swimmer3d.Swimmer3D, times, chunk: int = 128) -> np.ndarray:
    """``[len(times), 6, nodes]``: body-frame x, y, tangent angle and their rates at ``times``."""
    kin = jax.jit(jax.vmap(lambda t: swimmer3d.kinematics(sw, t)))
    times = np.asarray(times, dtype=np.float64)
    rows = []
    for a in range(0, times.size, chunk):
        frame, rate = kin(jnp.asarray(times[a:a + chunk]))
        rows.append(np.concatenate([np.asarray(frame.midline), np.asarray(frame.angle)[:, None, :],
                                    np.asarray(rate.midline), np.asarray(rate.angle)[:, None, :]], axis=1))
    return np.ascontiguousarray(np.concatenate(rows, axis=0))


def step_times(t0: float, dt: float, nsteps: int) -> np.ndarray:
    """Time levels of ``nsteps`` steps, accumulated as the reference step does (``t + dt``)."""
    out = np.empty(nsteps + 1, dtype=np.float64)
    t = np.float64(t0)
    for k in range(nsteps + 1):
        out[k] = t
        t = t + np.float64(dt)
    return out


INFLUENCE = {"full": (0, 0), "reuse": (1, 1)}   # name -> (influence, predict)
# the sampling constants of fluidcraft.ref.swimmer3d.swept_distance (its defaults)
SAMPLES, GOLDEN, BRACKET = 24, 20, 3.0

class GaitDrive3D:
    """The gait control (:mod:`fluidcraft.ref.control`, ``gait``) of a swimmer whose device reads a kinematics table
    row by row: :class:`Swim3D` and the nested step of the private tree. The class needs ``sw``, ``table`` (the
    host copy, ``[rows, 6, nodes]``), ``bodies``, ``phases``, ``dt``, ``times``, ``body_state()`` and the extension's
    ``set_part``; its :meth:`advance` calls :meth:`_gait_before` and :meth:`_gait_after` around the steps."""

    _gait = None
    _gait_state = None
    _gait_next = None
    _gait_kin = None

    def _gait_ok(self) -> bool:
        return self.bodies == 1 and self.phases[0] == 0.0 and self.sw.recoil != "full"

    def set_gait(self, rate, state=None) -> None:
        """The gait control: the swimmer's gait state (its midline's argument: the time, or a vector) runs at
        ``rate`` from the next step on, until it is set again, as the reference's deforming step does with
        ``control={"gait": rate}``. ``state`` sets the gait state at the current step (default: the one this control
        left, or the time of the current step). Before each later ``advance`` the rows of the kinematics table that
        its steps read are computed by the reference's :func:`fluidcraft.ref.swimmer3d.kinematics` along ``rate`` and
        written to the device; the table's other rows and the recorded step stay as they are. Needs one body
        without a phase and ``recoil`` ``"translation"`` or ``"none"``."""
        if self.bodies != 1 or self.phases[0] != 0.0:
            raise NotImplementedError("set_gait: one body without a phase")
        if self.sw.recoil == "full":
            raise ValueError("set_gait: a gait driven from outside needs recoil 'translation' or 'none'")
        if state is None:
            state = self._gait_state if self._gait is not None else self.times[int(self.body_state()["step"])]
        z = np.asarray(state, dtype=np.float64)
        r = np.asarray(rate, dtype=np.float64)
        if r.shape != z.shape:
            raise ValueError(f"set_gait: rate needs the shape of the gait state {z.shape}, got {r.shape}")
        self._gait, self._gait_state = r, z

    def gait_rows(self, state, rate, nsteps: int) -> tuple:
        """The table rows of ``nsteps`` steps from the gait state ``state`` at ``rate`` (``[nsteps + 1, 6, nodes]``,
        the reference's arithmetic ``z1 = z + dt * rate`` per step) and the gait state after them."""
        r = np.asarray(rate, dtype=np.float64)
        zs = [np.asarray(state, dtype=np.float64)]
        for _ in range(int(nsteps)):
            zs.append(zs[-1] + np.float64(self.dt) * r)
        if self._gait_kin is None:
            sw = self.sw
            self._gait_kin = jax.jit(jax.vmap(lambda zz, rr: swimmer3d.kinematics(sw, zz, rr), in_axes=(0, None)))
        frame, vel = self._gait_kin(jnp.asarray(np.stack(zs)), jnp.asarray(r))
        rows = np.concatenate([np.asarray(frame.midline), np.asarray(frame.angle)[:, None, :],
                               np.asarray(vel.midline), np.asarray(vel.angle)[:, None, :]], axis=1)
        return np.ascontiguousarray(rows), zs[-1]

    def _gait_before(self, nsteps: int) -> None:
        """Rows ``step .. step + nsteps`` of the device's table for the gait state and rate."""
        if self._gait is None:
            return
        step = int(self.body_state()["step"])
        if step + nsteps >= self.table.shape[0]:
            raise ValueError(f"the kinematics table has {self.table.shape[0]} rows; step {step} + {nsteps} needs more")
        rows, self._gait_next = self.gait_rows(self._gait_state, self._gait, nsteps)
        self.s.set_part("table", step * 6 * self.table.shape[2], rows)

    def _gait_after(self) -> None:
        if self._gait is not None:
            self._gait_state = self._gait_next



class Swim3D(GaitDrive3D):
    """Swimmers on the 3D step's all-periodic flow (``Swim`` of ``_fluidcraft_step3d``).

    ``grid``: the reference :class:`fluidcraft.ref.grid.Grid` (all periodic); ``sw``: the
    :class:`fluidcraft.ref.swimmer3d.Swimmer3D`; ``measure``: its :func:`fluidcraft.ref.swimmer3d.make_measure` (the window
    and the sampling constants are taken from it). ``nsteps`` time levels after ``t0`` are tabulated. ``dofs``: 0
    (prescribed motion), 4 or 6. ``influence``: "full" or "reuse". ``mg_dtype``: precision of the V-cycle (float32:
    flexible CG). ``cull``: skip the far points of the window. The sampling constants are those of
    :func:`fluidcraft.ref.swimmer3d.swept_distance` (:data:`SAMPLES`, :data:`GOLDEN`, :data:`BRACKET`). ``fringe``: a
    :class:`fluidcraft.ref.fringe.Fringe`.

    Several bodies: ``bodies`` swimmers of ``sw``'s profile, each with ``dofs`` free modes; ``phases`` the time
    offsets of their kinematics (body ``b`` deforms as ``sw`` at ``t + phases[b]``); ``density_ratio`` one value or
    one per body; ``force`` all bodies' modes in a row. The shared window is ``window`` (cells) or
    ``measure.window`` widened by ``spread`` (the extent of the bodies' centres per direction, lengths) plus
    ``drift`` on each side. ``contact_cells``: a point within ``eps + contact_cells h`` of two bodies is a contact.
    ``fringe_body``: the following window centred on this body (default: the middle of the centres' bounding box).

    ``power``: the work each body does on the fluid over each step, in the record (:meth:`history` ``"work"``, steps
    by bodies); free bodies only; the step's other bits do not change.

    The state is in the reference's layout, as is the flow's. The controls (:attr:`controls`): the force
    (:meth:`set_control`) and the gait (:meth:`set_gait`, of :class:`GaitDrive3D`)."""

    def __init__(self, grid, sw: swimmer3d.Swimmer3D, measure, nu: float, dt: float, nsteps: int, *,
                 eps_cells: float = 1.0, dofs: int = 0, influence: str = "full", weak_link: float = 0.0,
                 sigma: bool = True, tol: float = 1e-10, maxiter: int = 500, mg_dtype=np.float64,
                 density_ratio=1.0, force=None, t0: float = 0.0, cull: bool = True,
                 report: bool = True, fringe=None, convection=None,
                 host: bool = False, hist_cap: int = 1024, lz: int = 0, plz: int = 0, bodies: int = 1, phases=None,
                 window=None, spread=(0.0, 0.0, 0.0), drift: float = 0.25, contact_cells: float = 2.0,
                 coarse: str = "window", power: bool = False, fringe_body: int | None = None):
        from .schemes import scheme_code

        ext = c3.extension()
        if ext is None or not hasattr(ext, "Swim"):
            raise RuntimeError(c3.unavailable_reason())
        if grid.ndim != 3 or not all(grid.periodic):
            raise ValueError("an all-periodic 3D grid")
        self.grid, self.h, self.dt = grid, float(grid.h), float(dt)
        self.sw = sw
        self.shape = tuple(int(n) for n in grid.shape)
        self.dtype = np.dtype(mg_dtype)
        self.bodies, self.dofs = int(bodies), int(dofs)
        self.m = self.bodies * self.dofs
        self.phases = [0.0] * self.bodies if phases is None else [float(v) for v in phases]
        self.times = step_times(t0, dt, nsteps)
        if self.bodies == 1 and self.phases[0] == 0.0:
            table = kinematics_table(sw, self.times)
        else:
            table = np.concatenate([kinematics_table(sw, self.times + np.float64(p)) for p in self.phases], axis=0)
        self.body_window = tuple(int(w) for w in measure.window)
        if self.bodies == 1:
            self.window = self.body_window
        elif window is not None:
            self.window = tuple(int(w) for w in window)
        else:
            self.window = tuple(min(int(n), int(w) + int(math.ceil((float(sp) + 2.0 * drift) / self.h)) + 2)
                                for n, w, sp in zip(self.shape, self.body_window, spread))
        if coarse not in ("whole", "window"):
            raise ValueError("coarse: 'whole' or 'window'")
        self.coarse = coarse
        shapes, flags = p3.level_shapes(self.shape)
        if coarse == "window":  # S4b: the coarse levels on the body window
            shapes, flags, widths = level_windows(self.shape, self.window)
            if not all(flags[0]):
                raise NotImplementedError("the fine level must halve every direction")
            if list(widths[-1]) != list(shapes[-1]):
                raise NotImplementedError("the body window must cover the coarsest level")
            widths = [list(w) for w in widths]
        else:
            widths = [list(s) for s in shapes]
        self.shapes, self.widths = shapes, widths
        nlev = len(shapes)
        pcfg = {"n": list(self.shape), "h": self.h, "levels": nlev, "lshape": [list(s) for s in shapes],
                "coarsen": [[int(f) for f in fl] for fl in flags], "wstart": [[0, 0, 0] for _ in shapes],
                "wwidth": widths, "wdev": int(coarse == "window"), "mg_f32": int(self.dtype == np.float32),
                "tol": float(tol),
                "maxiter": int(maxiter), "tail_level": -1, "lz": int(plz), "periodic": [1, 1, 1]}
        fcfg = {"n": list(self.shape), "h": self.h, "nu": float(nu), "policy": 0, "coef": 1.0, "dt": self.dt,
                "scheme": scheme_code(convection), "tol": float(tol), "lz": int(lz), "hist_cap": 65536, "warm": 0,
                "buffers": 0, "host": int(bool(host)), "periodic": [1, 1, 1], "ghost": [0, 0, 0], "moving": 1,
                "module_start": 1, "poisson": pcfg}
        prof = sw.profile
        scfg = {"n": list(self.shape), "h": self.h, "eps": float(eps_cells) * self.h, "win": list(self.window),
                "bwin": list(self.body_window), "bodies": self.bodies, "dofs": self.dofs, "sigma": int(bool(sigma)),
                "weak_link": float(weak_link), "link_sweeps": 4 * int(np.ceil(eps_cells)) + 2,
                "contact_cells": float(contact_cells), "cull": int(bool(cull)), "nodes": int(sw.nodes),
                "ds": float(sw.ds), "length": float(prof.length),
                "prof": [float(prof.w_h), float(prof.s_b), float(prof.s_t), float(prof.w_t), float(prof.a),
                         float(prof.b)],
                "samples": SAMPLES, "golden": GOLDEN, "newton": int(swimmer3d._FOOT_NEWTON),
                "bisect": int(swimmer3d._BISECT), "bracket": BRACKET, "rows": int(self.times.size)}
        inf, predict = INFLUENCE[influence]
        dens = np.broadcast_to(np.asarray(density_ratio, dtype=np.float64), (self.bodies,))
        force = [0.0] * self.m if force is None else [float(v) for v in force]
        self.power = bool(power)
        if self.power and self.m == 0:
            raise ValueError("power needs free bodies (dofs 4 or 6)")
        self.fringe_body = fringe_body
        if fringe_body is not None and not 0 <= int(fringe_body) < self.bodies:
            raise ValueError(f"fringe_body must name one of the {self.bodies} bodies, got {fringe_body!r}")
        run = {"hist_cap": int(hist_cap), "dens": [float(v) for v in dens], "force": force, "influence": inf,
               "predict": predict, "report": int(bool(report)), "power": int(self.power),
               "fringe_body": -1 if fringe_body is None else int(fringe_body)}
        if fringe is not None:
            on = [a is not None for a in fringe.ahead]
            run.update(fringe_on=[int(v) for v in on],
                       fringe_ahead=[float(a) if v else 0.0 for a, v in zip(fringe.ahead, on)],
                       fringe_half=[0.5 * float(w) if v else 1.0 for w, v in zip(fringe.width, on)],
                       fringe_rate=float(fringe.rate(self.dt)), fringe_reset=int(fringe.tau == 0.0))
        self.fcfg, self.scfg, self.run = fcfg, scfg, run
        capacity.require_shape(grid.shape, "swim3d")
        self.s = ext.Swim(fcfg, scfg, run)
        self.table = np.ascontiguousarray(table)
        self.s.set("table", self.table)
        self.s.set("width", np.ascontiguousarray(np.asarray(sw.width, dtype=np.float64)))
        self.s.set("frac", np.ascontiguousarray(np.asarray(jnp.linspace(0.0, 1.0, SAMPLES, dtype=jnp.float64))))
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(self.dtype))
        ones = np.ones(self.shape)
        for d in range(3):
            self.s.poisson_set(f"w{d}", ones)
        uni = uniform_stencils(self.shape, self.h)
        for k in range(1, nlev - 1):
            self.s.poisson_set(f"uni{k}", cast(np.asarray(uni[k - 1]).reshape(p3.STENCIL)))
            if coarse == "window":  # float64, for the window passes' reads outside the level above's window
                self.s.set(f"uni{k}", np.ascontiguousarray(np.asarray(uni[k - 1], dtype=np.float64).reshape(-1)))
        self.s.prepare()

    def set_state(self, u=None, phi=None, xc=None, yaw=0.0, q=None, q_prev=None, step: int = 0) -> None:
        zeros = np.zeros(self.shape)
        for d in range(3):
            self.s.set(f"u{d}", np.ascontiguousarray(zeros if u is None else np.asarray(u[d], dtype=np.float64)))
        self.s.set("x2", np.ascontiguousarray(zeros if phi is None else 0.5 * np.asarray(phi, dtype=np.float64)))
        if xc is None:
            xc = [[0.5 * self.shape[0] * self.h, (b + 0.5) * self.shape[1] * self.h / self.bodies,
                   0.5 * self.shape[2] * self.h] for b in range(self.bodies)]
        xs = np.asarray(xc, dtype=np.float64).reshape(self.bodies, 3)
        ys = np.broadcast_to(np.asarray(yaw, dtype=np.float64), (self.bodies,))
        qv = [0.0] * self.m if q is None else [float(v) for v in np.asarray(q)]
        qp = qv if q_prev is None else [float(v) for v in np.asarray(q_prev)]
        self.s.set_bodies([float(v) for v in xs.ravel()], [float(v) for v in ys], qv, qp, float(self.times[step]),
                          int(step))

    def body_state(self) -> dict:
        v = np.asarray(self.s.state())
        nb, m = self.bodies, self.m
        pose = v[2:2 + 4 * nb].reshape(nb, 4)
        o = 2 + 4 * nb
        out = {"t": float(v[0]), "step": int(v[1]), "q": v[o:o + m].copy(), "q_prev": v[o + m:o + 2 * m].copy(),
               "first_contact": int(v[o + 2 * m]), "first_escape": int(v[o + 2 * m + 1])}
        if nb == 1:
            out.update(xc=pose[0, :3].copy(), yaw=float(pose[0, 3]))
        else:
            out.update(xc=pose[:, :3].copy(), yaw=pose[:, 3].copy())
        return out

    def state(self) -> dict:
        n = int(np.prod(self.shape))
        u = tuple(np.asarray(self.s.get_f64(f"u{d}", n)).reshape(self.shape) for d in range(3))
        phi = 2.0 * np.asarray(self.s.get_f64("x2", n)).reshape(self.shape)
        return {"u": u, "phi": phi, **self.body_state()}

    @property
    def controls(self) -> dict:
        """The control inputs this step takes, name -> shape (:mod:`fluidcraft.ref.control`)."""
        out = {"force": (self.m,)}
        if self._gait_ok():
            out["gait"] = "the shape of the gait state"
        return out

    def set_control(self, force) -> None:
        """The control (:mod:`fluidcraft.ref.control`): a generalized force over rho_f per mode, all bodies' modes in
        a row (as ``force``), added to ``force`` from the next step on, until it is set again. Zero gives the step
        without control bit for bit (``force + 0``)."""
        a = np.asarray(force, dtype=np.float64)
        if a.shape != (self.m,):
            raise ValueError(f"set_control: shape ({self.m},) (all bodies' modes in a row), got {a.shape}")
        self.s.set_control([float(v) for v in a])

    def advance(self, n: int) -> None:
        self._gait_before(int(n))
        self.s.advance(int(n))
        self._gait_after()

    def history_rows(self, n: int):
        """The raw records of the last ``n`` steps (swim.cu step_end), one row per step."""
        return np.asarray(self.s.history(int(n)), dtype=np.float64).reshape(-1, self.s.history_width())

    def history(self, n: int) -> dict:
        """Named columns of the last ``n`` steps' records (swim.cu step_end); several bodies: ``xc`` (steps, bodies,
        3), ``yaw`` (steps, bodies)."""
        return self.parse_history(self.history_rows(n))

    def parse_history(self, rows) -> dict:
        """Named columns of raw records (:meth:`history_rows`, or several of them stacked)."""
        rows = np.asarray(rows, dtype=np.float64)
        nb, m = self.bodies, self.m
        out, o = {"t": rows[:, 0]}, 1
        pose = rows[:, o:o + 4 * nb].reshape(-1, nb, 4)
        o += 4 * nb
        out["xc"] = pose[:, 0, :3] if nb == 1 else pose[:, :, :3]
        out["yaw"] = pose[:, 0, 3] if nb == 1 else pose[:, :, 3]
        for name in ("q", "frame", "correction"):
            out[name] = rows[:, o:o + m]
            o += m
        cg = rows[:, o:o + 2 * (1 + m)].reshape(-1, 2, 1 + m)
        o += 2 * (1 + m)
        res = rows[:, o:o + 2 * (1 + m)].reshape(-1, 2, 1 + m)
        o += 2 * (1 + m)
        out["cg"] = cg.astype(np.int64)
        out["residual"] = res
        out["imbalance"] = rows[:, o:o + 2]
        o += 2
        out["extent"], out["fluid"], out["contact"], out["escape"] = (rows[:, o + i] for i in range(4))
        o += 4
        if self.power:
            out["work"] = rows[:, o:o + nb]
        return out

    def recipe(self) -> list:
        return list(self.s.recipe())
