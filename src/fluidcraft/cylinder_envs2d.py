"""The batched 2D cylinder-channel environments: many cases of one grid marched together on one GPU.

For design search and reinforcement learning. A batch of ``n`` environments shares the grid and the
time step; each environment has its own state and its own parameters, set at :meth:`CylinderEnvs2D.reset`,
and an action the caller may change between steps.

The interface is gym-like (the reference layer runs in float64, so ``jax_enable_x64`` must be on):

>>> jax.config.update("jax_enable_x64", True)
>>> envs = CylinderEnvs2D(CylinderChannel2D(level=1, alpha_max=1.0), n=256, backend="cuda", control_steps=10)
>>> obs = envs.reset(re=np.linspace(60.0, 200.0, 256))
>>> obs = envs.step(alpha)          # (256,) rotation rates, held for 10 steps

``obs`` holds ``t`` (the time after the call), the drag and lift coefficients of every step,
``c_d`` and ``c_l`` of shape (n, control_steps), the CG iterations of both projections of every
step (n, control_steps, 2) and, with ``probes=True``, the velocity at the case's probe points
(n, P, 2) after the call.

Cases:

* :class:`CylinderChannel2D`: the channel of :mod:`fluidcraft.cases.flows.schaefer_turek_2d` (Schaefer & Turek 2D-2
  geometry) with a fixed cylinder immersed by BDIM mixing. Per environment: Reynolds number, peak
  inflow speed (CUDA backend with ``inflow=True``) and the rotation rate of the cylinder, which is
  also the action.
* :class:`HeavingCylinder2D`: the same channel with the cylinder in prescribed transverse motion
  ``y_c(t) = y_0 + A sin(2 pi f t)``. Per environment: Reynolds number, amplitude and frequency.
  Reference backend only.

Backends:

* ``"cuda"``: the whole-step CUDA solver (:class:`fluidcraft.cuda.Flow2D`) with its
  environment axis, the viscosity of each environment (``env_nu``), its body velocity ``a_e m``
  (``actuation``) and its boundary data (``env_bc``). Every environment equals the run of a solver of
  one environment with its parameters bit for bit, and that run equals the reference step within the
  tolerances of K1 (``tests/suite/test_cylinder_envs2d.py``). The probes copy the whole state from the device.
* ``"ref"``: ``jax.vmap`` of the reference step (:func:`fluidcraft.ref.boundary.make_bounded_immersed_step`,
  or :func:`fluidcraft.ref.prescribed_rigid.make_prescribed_step` for the moving body; BDIM mixing, central
  convection, the multigrid-preconditioned CG). It is the judge of the CUDA backend and runs without
  the extension (on a CPU too). Every member equals the reference step run alone within 1e-12 (XLA
  compiles the batched and the single graph differently, so the bits may differ).

Any composition: :class:`fluidcraft.env.StepEnvs` batches any reference step that takes a control
(:mod:`fluidcraft.ref.control`) with ``jax.vmap``, with the same ``reset``/``step`` loop.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.flows import schaefer_turek_2d
from .ref import bdim, ops
from .ref.bdim import measure
from .ref.boundary import make_bounded_immersed_step, make_fill, poisson_weights
from .ref.poisson import make_preconditioner
from .ref.prescribed_rigid import PrescribedBody, hydrodynamic_force, make_prescribed_step

CONVECTION = "central"            # the convection scheme of the 2D fixed-body CUDA step
BACKENDS = ("cuda", "ref")
PROBES = ((0.30, 0.20), (0.40, 0.20), (0.50, 0.20), (0.40, 0.26), (0.40, 0.14), (0.70, 0.20))


def _x64():
    if not jax.config.jax_enable_x64:
        raise RuntimeError("the reference layer runs in float64: jax.config.update('jax_enable_x64', True) first")


def _vector(value, n, name, low=None, high=None, positive=False):
    v = np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)).copy()
    if np.any(~np.isfinite(v)):
        raise ValueError(f"{name} must be finite")
    if positive and np.any(v <= 0.0):
        raise ValueError(f"{name} must be positive")
    if low is not None and np.any(v < low * (1.0 - 1e-12)):
        raise ValueError(f"{name} below {low} (the case's time step is set for its range)")
    if high is not None and np.any(np.abs(v) > high * (1.0 + 1e-12)):
        raise ValueError(f"|{name}| above {high} (the case's time step is set for its range)")
    return v


class _Channel:
    """The channel of B2 on grid ``level`` with peak inflow speed ``um`` (shared parts of the cases)."""

    def __init__(self, level: int, um: float, probes):
        _x64()
        self.level, self.um = int(level), float(um)
        self.ubar = 2.0 * self.um / 3.0
        grid = schaefer_turek_2d.make_grid(self.level)
        self.grid, self.h = grid, grid.h
        self.bc = schaefer_turek_2d.boundary_conditions(self.um)
        self._initial = {}
        self.u0 = self.initial_for(self.um)
        self.probe_points = tuple(tuple(float(v) for v in p) for p in probes)
        self.probe_index = tuple(tuple(_nearest_face(grid, p, d) for d in range(grid.ndim))
                                 for p in self.probe_points)

    def ubar_of(self, um):
        return 2.0 * np.asarray(um, dtype=np.float64) / 3.0

    def nu(self, re, um=None):
        """Viscosity of Reynolds number ``re`` (scalar or array) at peak inflow ``um`` (default the case's)."""
        ubar = self.ubar if um is None else self.ubar_of(um)
        return ubar * schaefer_turek_2d.DIAMETER / np.asarray(re, dtype=np.float64)

    @property
    def coefficient(self) -> float:
        """``2 / (Ubar^2 D)``: force per unit length to force coefficient (unit density)."""
        return 2.0 / (self.ubar ** 2 * schaefer_turek_2d.DIAMETER)

    def coefficient_of(self, um):
        return 2.0 / (self.ubar_of(um) ** 2 * schaefer_turek_2d.DIAMETER)

    def bc_for(self, um: float):
        return schaefer_turek_2d.boundary_conditions(float(um))

    def initial_for(self, um: float):
        """B2's initial state at peak inflow ``um``: Poiseuille flow with a vortex behind the cylinder (filled)."""
        um = float(um)
        if um not in self._initial:
            fill = make_fill(self.grid, self.bc_for(um))
            self._initial[um] = tuple(jnp.asarray(c) for c in fill(schaefer_turek_2d.initial_velocity(self.grid, um, perturb=True)))
        return self._initial[um]

    def probe_values(self, u) -> np.ndarray:
        """Velocity at the probe points (nearest face of each component): (..., P, 2) from u of (..., *shape)."""
        out = [[np.asarray(u[d])[(Ellipsis,) + idx[d]] for d in range(self.grid.ndim)] for idx in self.probe_index]
        return np.stack([np.stack(row, axis=-1) for row in out], axis=-2)


class CylinderChannel2D(_Channel):
    """The channel of B2 with a fixed cylinder that may rotate about its axis.

    Channel of height 0.41, parabolic inflow of peak speed ``um``, convective outflow, no-slip
    walls; cylinder of diameter ``D = 0.1`` at (0.2, 0.2), immersed by BDIM mixing (band half-width
    one cell); grid level ``level`` of :func:`fluidcraft.cases.flows.schaefer_turek_2d.make_grid` (``D / h`` = 15.1, 30.2,
    60.5 for levels 0, 1, 2; -1 is a smoke-test grid). ``Re = Ubar D / nu`` with ``Ubar = 2 um / 3``
    of each environment; the force coefficients are ``2 F / (Ubar^2 D)`` (unit density).

    Actuation: the body velocity is ``alpha`` times the rigid rotation whose surface speed is the
    environment's ``Ubar``, so ``alpha = Omega D / (2 Ubar)``, positive counter-clockwise.

    The time step serves the whole batch: ``min(0.5 h^2 / (4 nu_max), 0.25 h / (um_max (1 + 2 alpha_max / 3)))``
    with ``nu_max`` of ``re_min`` at ``um_max`` (the limits of :mod:`fluidcraft.cases.flows.schaefer_turek_2d`), or ``dt``
    when given. ``um_max`` defaults to ``um``.
    """

    def __init__(self, level: int = 0, um: float = 1.5, re_min: float = 50.0, alpha_max: float = 0.0,
                 dt: float | None = None, probes=PROBES, um_max: float | None = None):
        super().__init__(level, um, probes)
        self.re_min, self.alpha_max = float(re_min), float(alpha_max)
        self.um_max = self.um if um_max is None else float(um_max)
        if self.um_max < self.um:
            raise ValueError("um_max must be at least um")
        h, grid = self.h, self.grid
        nu_max = self.nu(self.re_min, self.um_max)
        limit = min(schaefer_turek_2d.DIFFUSION_SAFETY * h * h / (4.0 * nu_max),
                    schaefer_turek_2d.CFL * h / (self.um_max * (1.0 + abs(self.alpha_max) * 2.0 / 3.0)))
        self.dt = float(limit if dt is None else dt)
        self.imm = measure(grid, schaefer_turek_2d.cylinder_sdf, schaefer_turek_2d.at_rest, schaefer_turek_2d.EPS_CELLS)
        omega_unit = 2.0 * self.ubar / schaefer_turek_2d.DIAMETER          # Omega of alpha = 1 at the case's um
        x0, y0 = grid.faces(0)
        x1, y1 = grid.faces(1)
        self.mode = (jnp.asarray(-omega_unit * (y0 - schaefer_turek_2d.CENTRE[1])), jnp.asarray(omega_unit * (x1 - schaefer_turek_2d.CENTRE[0])))
        dtype = self.u0[0].dtype
        self.own = (tuple(jnp.asarray(schaefer_turek_2d.cylinder_sdf(grid.faces(d))[0] < schaefer_turek_2d.OWN_MARGIN, dtype=dtype)
                          for d in range(grid.ndim)),
                    jnp.asarray(schaefer_turek_2d.cylinder_sdf(grid.centres())[0] < schaefer_turek_2d.OWN_MARGIN, dtype=dtype))

    def amplitude(self, alpha, um):
        """The actuation amplitude ``a`` of the body velocity ``a m`` for rotation ``alpha`` at inflow ``um``."""
        return np.asarray(alpha, dtype=np.float64) * (self.ubar_of(um) / self.ubar)


class HeavingCylinder2D(_Channel):
    """The channel of B2 with the cylinder in prescribed transverse motion.

    ``y_c(t) = 0.2 + A D sin(2 pi F Ubar t / D)``: amplitude ``A`` in diameters, frequency ``F = f D / Ubar``
    (the units of a Strouhal number). The body is immersed by BDIM mixing at its position and velocity of
    the end of each step (:func:`fluidcraft.ref.prescribed_rigid.make_prescribed_step`, which also gives the
    force of the fluid on the body). ``amplitude_max`` must keep the band of the cylinder off the walls.
    Time step: ``min(0.5 h^2 / (4 nu_max), 0.25 h / (um + 2 pi A_max F_max Ubar))``, or ``dt``.
    """

    def __init__(self, level: int = 0, um: float = 1.5, re_min: float = 50.0, amplitude_max: float = 0.5,
                 frequency_max: float = 0.5, dt: float | None = None, probes=PROBES):
        super().__init__(level, um, probes)
        self.re_min = float(re_min)
        self.amplitude_max, self.frequency_max = float(amplitude_max), float(frequency_max)
        if 0.2 - (self.amplitude_max + 0.5) * schaefer_turek_2d.DIAMETER < 6.0 * self.h:   # own margin 4 h, band 1 h
            raise ValueError("amplitude_max takes the cylinder too close to the wall")
        h = self.h
        peak = 2.0 * math.pi * self.amplitude_max * self.frequency_max * self.ubar
        limit = min(schaefer_turek_2d.DIFFUSION_SAFETY * h * h / (4.0 * self.nu(self.re_min)), schaefer_turek_2d.CFL * h / (self.um + peak))
        self.dt = float(limit if dt is None else dt)

    def motion(self, amplitude, frequency):
        """``PrescribedBody`` of amplitude ``A`` (diameters) and frequency ``F`` (``f D / Ubar``); traced values allowed."""
        a = amplitude * schaefer_turek_2d.DIAMETER
        omega = 2.0 * jnp.pi * frequency * self.ubar / schaefer_turek_2d.DIAMETER
        x0, y0 = schaefer_turek_2d.CENTRE

        def sdf(points, xc):
            dx, dy = points[0] - xc[0], points[1] - xc[1]
            r = jnp.sqrt(dx * dx + dy * dy)
            rs = jnp.where(r > 0.0, r, 1.0)
            return r - 0.5 * schaefer_turek_2d.DIAMETER, (dx / rs, dy / rs)

        def position(t):
            return (jnp.asarray(x0, dtype=jnp.float64), y0 + a * jnp.sin(omega * t))

        def velocity(t):
            return jnp.stack([jnp.zeros_like(omega * t), a * omega * jnp.cos(omega * t), jnp.zeros_like(omega * t)])

        return PrescribedBody(sdf, position, velocity)


def _nearest_face(grid, point, d: int) -> tuple:
    pts = grid.faces(d)
    dist2 = sum((np.asarray(x) - v) ** 2 for x, v in zip(pts, point))
    return tuple(int(i) for i in np.unravel_index(int(np.argmin(dist2)), grid.shape))


# --------------------------------------------------------------------------- reference marches

def _channel_march(case: CylinderChannel2D, nsteps: int, tol: float):
    """``march(u, phi, nu, a, imm) -> (u, phi, force (nsteps, 2), iterations (nsteps, 2))``: the reference step
    with the momentum-exchange force of :mod:`fluidcraft.cases.flows.schaefer_turek_2d` (unit density), body velocity ``a m``."""
    grid, dt, bc = case.grid, case.dt, case.bc
    h = grid.h
    own_f, own_c = case.own
    vol = h ** grid.ndim
    mode = case.mode

    def pressure_part(mu, phi):
        out = []
        for j in range(grid.ndim):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(grid.ndim))
            out.append(vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
        return jnp.stack(out)

    def impulse(mu, f, mixed, phi):
        mix_part = jnp.stack([vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j])) for j in range(grid.ndim)])
        return mix_part + pressure_part(mu, phi)

    def march(u, phi, nu, a, imm, bc=bc):
        step = make_bounded_immersed_step(grid, nu, dt, bc, convection=CONVECTION, tol=tol)
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)
        imm_e = bdim.with_body(imm, tuple(a * m for m in mode))

        def body(carry, _):
            u, phi = carry
            u, phi, st = step(u, phi, imm_e, precond)
            q = 0.5 * impulse(mu, st["f1"], st["mixed1"], st["phi1"]) \
                + impulse(mu, st["w"], st["mixed2"], st["phi2"])
            return (u, phi), {"force": -q / dt, "iterations": st["iterations"]}

        (u, phi), hist = jax.lax.scan(body, (u, phi), None, length=nsteps)
        return u, phi, hist["force"], hist["iterations"]

    return march


def _heave_march(case: HeavingCylinder2D, nsteps: int, tol: float):
    """``march(u, phi, t, nu, amplitude, frequency) -> (u, phi, force (nsteps, 2), iterations (nsteps, 2),
    y (nsteps,))``: :func:`fluidcraft.ref.prescribed_rigid.make_prescribed_step` with the hydrodynamic force."""
    grid, dt, bc = case.grid, case.dt, case.bc

    def march(u, phi, t, nu, amplitude, frequency):
        body = case.motion(amplitude, frequency)
        step = make_prescribed_step(grid, nu, dt, bc, body, eps_cells=schaefer_turek_2d.EPS_CELLS, convection=CONVECTION, tol=tol)

        def advance(carry, k):
            u, phi = carry
            t0 = t + k * dt
            u, phi, out = step(u, phi, t0)
            force = hydrodynamic_force(out["impulse"], body.velocity(t0), body.velocity(t0 + dt), out["mass"], dt)
            return (u, phi), {"force": force[:2], "iterations": out["iterations"],
                              "y": body.position(t0 + dt)[1]}

        (u, phi), hist = jax.lax.scan(advance, (u, phi), jnp.arange(nsteps, dtype=jnp.float64))
        return u, phi, hist["force"], hist["iterations"], hist["y"]

    return march


@functools.lru_cache(maxsize=32)
def _compiled(case, nsteps: int, tol: float, batched: bool):
    if isinstance(case, HeavingCylinder2D):
        march = _heave_march(case, nsteps, tol)
        axes = (0, 0, None, 0, 0, 0)
    else:
        march = _channel_march(case, nsteps, tol)
        axes = (0, 0, 0, 0, None)
    return jax.jit(jax.vmap(march, in_axes=axes) if batched else march)


@functools.lru_cache(maxsize=32)
def _compiled_channel_um(case: CylinderChannel2D, nsteps: int, tol: float, um: float):
    march = _channel_march(case, nsteps, tol)
    bc = case.bc_for(um)
    return jax.jit(lambda u, phi, nu, a, imm: march(u, phi, nu, a, imm, bc=bc))


def reference_run(case: CylinderChannel2D, re: float, alpha: float, nsteps: int, u0=None, phi0=None,
                  tol: float = 1e-10, um: float | None = None) -> dict:
    """One environment of :class:`CylinderChannel2D` marched by the reference step (no vmap): the judge of both
    backends. ``um``: its peak inflow (default the case's), with the initial state of that inflow."""
    um = case.um if um is None else float(um)
    u = case.initial_for(um) if u0 is None else tuple(jnp.asarray(c) for c in u0)
    phi = jnp.zeros(case.grid.shape) if phi0 is None else jnp.asarray(phi0)
    run = (_compiled(case, int(nsteps), float(tol), False) if um == case.um
           else _compiled_channel_um(case, int(nsteps), float(tol), um))
    u, phi, force, iters = run(u, phi, jnp.asarray(case.nu(re, um)), jnp.asarray(float(case.amplitude(alpha, um))),
                               case.imm)
    return {"u": tuple(np.asarray(c) for c in u), "phi": np.asarray(phi), "force": np.asarray(force),
            "iterations": np.asarray(iters)}


def reference_heave_run(case: HeavingCylinder2D, re: float, amplitude: float, frequency: float, nsteps: int,
                        u0=None, phi0=None, t0: float = 0.0, tol: float = 1e-10) -> dict:
    """One environment of :class:`HeavingCylinder2D` marched by the reference step (no vmap)."""
    u = case.u0 if u0 is None else tuple(jnp.asarray(c) for c in u0)
    phi = jnp.zeros(case.grid.shape) if phi0 is None else jnp.asarray(phi0)
    run = _compiled(case, int(nsteps), float(tol), False)
    u, phi, force, iters, y = run(u, phi, jnp.asarray(float(t0)), jnp.asarray(case.nu(re)),
                                  jnp.asarray(float(amplitude)), jnp.asarray(float(frequency)))
    return {"u": tuple(np.asarray(c) for c in u), "phi": np.asarray(phi), "force": np.asarray(force),
            "iterations": np.asarray(iters), "y": np.asarray(y)}


class CylinderEnvs2D:
    """``n`` environments of one case on one device (see the module text).

    ``control_steps``: solver steps per :meth:`step` (the action is held over them).
    ``mg_dtype`` (CUDA backend): precision of the V-cycle (float64, or float32 as in the fastest K1
    variants); ``options``: :class:`fluidcraft.cuda.Flow2D` options; ``tol``: CG tolerance.
    ``probes``: observe the velocity at the case's probe points after every :meth:`step`.
    ``inflow`` (CUDA backend, :class:`CylinderChannel2D`): each environment may have its own peak inflow speed.
    """

    def __init__(self, case, n: int, backend: str = "cuda", control_steps: int = 1,
                 mg_dtype=np.float64, options=None, tol: float = 1e-10, probes: bool = True, inflow: bool = False):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        if int(n) < 1:
            raise ValueError(f"need at least one environment, got n={n}")
        if int(control_steps) < 1:
            raise ValueError(f"control_steps must be at least 1, got {control_steps}")
        self.case, self.n, self.backend = case, int(n), backend
        self.heave = isinstance(case, HeavingCylinder2D)
        if self.heave and backend != "ref":
            raise NotImplementedError("the heaving cylinder runs on the reference backend (backend='ref'): the CUDA "
                                      "moving-body step has no environment axis yet")
        if inflow and backend != "cuda":
            raise NotImplementedError("a peak inflow per environment needs the CUDA backend")
        self.control_steps = int(control_steps)
        self.tol, self.probes, self.inflow = float(tol), bool(probes), bool(inflow)
        self.t = 0.0
        self.params = None
        self.alpha = np.zeros(self.n)
        if backend == "cuda":
            from .cuda import Flow2D

            self.solver = Flow2D(case.grid, case.imm, float(case.nu(100.0)), case.dt, bc=case.bc, own=case.own,
                                     envs=self.n, mg_dtype=mg_dtype, options=options, tol=self.tol,
                                     convection=CONVECTION, env_nu=True, actuation=case.mode, env_bc=self.inflow)
        else:
            self.solver = None
            self._u = None
            self._phi = None
            self._run = None
            self._run_steps = None

    # ------------------------------------------------------------------ interface

    def reset(self, re, alpha=0.0, um=None, state=None, amplitude=None, frequency=None) -> dict:
        """Every environment to the case's initial state (or ``state = (u, phi)``, each (n, *shape) or
        shared), with its parameters (scalars or (n,)): Reynolds number ``re``;
        :class:`CylinderChannel2D`: rotation ``alpha`` and peak inflow ``um`` (default the case's);
        :class:`HeavingCylinder2D`: ``amplitude`` (diameters) and ``frequency`` (``f D / Ubar``)."""
        _x64()
        case, n = self.case, self.n
        p = {"re": _vector(re, n, "re", low=case.re_min, positive=True)}
        if self.heave:
            if amplitude is None or frequency is None:
                raise ValueError("the heaving cylinder needs amplitude and frequency")
            p["amplitude"] = _vector(amplitude, n, "amplitude", high=case.amplitude_max)
            p["frequency"] = _vector(frequency, n, "frequency", high=case.frequency_max)
            p["um"] = np.full(n, case.um)
        else:
            p["alpha"] = _vector(alpha, n, "alpha", high=abs(case.alpha_max))
            p["um"] = _vector(case.um if um is None else um, n, "um", high=case.um_max, positive=True)
            if not self.inflow and np.any(p["um"] != case.um):
                raise ValueError("a peak inflow per environment needs CylinderEnvs2D(..., inflow=True)")
        self.params = p
        self.alpha = p.get("alpha", np.zeros(n))
        shape = (n,) + tuple(case.grid.shape)
        if state is None:
            ums = np.unique(p["um"])
            if len(ums) == 1:
                u = case.initial_for(ums[0])
            else:
                u = tuple(np.stack([np.asarray(case.initial_for(v)[d]) for v in p["um"]]) for d in range(case.grid.ndim))
            phi = None
        else:
            u, phi = state
        if phi is None:
            phi = np.zeros(shape)
        self.t = 0.0
        if self.backend == "cuda":
            s = self.solver
            s.set_nu(case.nu(p["re"], p["um"]))
            if self.inflow:
                s.set_boundary([case.bc_for(v) for v in p["um"]])
            s.set_actuation(case.amplitude(p["alpha"], p["um"]))
            s.set_state(u, phi)
            s.fill_state()          # the boundary values of each environment's own inflow
            s.clear_history()
        else:
            self._u = tuple(jnp.broadcast_to(jnp.asarray(c), shape) for c in u)
            self._phi = jnp.broadcast_to(jnp.asarray(phi), shape)
        return self._observe(None, None)

    def step(self, action=None) -> dict:
        """Advance ``control_steps`` steps; ``action`` (scalar or (n,), :class:`CylinderChannel2D` only) sets the
        rotation rates first, ``None`` keeps them."""
        if self.params is None:
            raise RuntimeError("call reset() first")
        _x64()
        if int(self.control_steps) < 1:
            raise ValueError(f"control_steps must be at least 1, got {self.control_steps}")
        case, p = self.case, self.params
        if action is not None:
            if self.heave:
                raise ValueError("the heaving cylinder has no action: its motion is set at reset()")
            self.alpha = _vector(action, self.n, "alpha", high=abs(case.alpha_max))
            p["alpha"] = self.alpha
            if self.backend == "cuda":
                self.solver.set_actuation(case.amplitude(self.alpha, p["um"]))
        K = self.control_steps
        extra = {}
        if self.backend == "cuda":
            s = self.solver
            s.clear_history()
            s.advance(K)
            _, iters = s.history()
            force = np.moveaxis(s.forces(), 0, 1)            # (n, K, 2)
            iters = np.moveaxis(iters, 0, 1)
        else:
            if self._run is None or self._run_steps != K:
                self._run = _compiled(case, K, self.tol, True)
                self._run_steps = K
            nu = jnp.asarray(case.nu(p["re"]))
            if self.heave:
                u, phi, force, iters, y = self._run(self._u, self._phi, jnp.asarray(self.t), nu,
                                                    jnp.asarray(p["amplitude"]), jnp.asarray(p["frequency"]))
                extra["y"] = np.asarray(y)
            else:
                u, phi, force, iters = self._run(self._u, self._phi, nu, jnp.asarray(self.alpha), case.imm)
            self._u, self._phi = u, phi
            force, iters = np.asarray(force), np.asarray(iters)
        self.t += K * case.dt
        obs = self._observe(force, iters)
        obs.update(extra)
        return obs

    def state(self):
        """``(u, phi)``: velocity components and potential of every environment, (n, *shape) each (numpy)."""
        if self.backend == "cuda":
            return self.solver.state()
        return tuple(np.asarray(c) for c in self._u), np.asarray(self._phi)

    # ------------------------------------------------------------------ helpers

    def _observe(self, force, iters) -> dict:
        out = {"t": self.t}
        if force is not None:
            scale = self.case.coefficient_of(self.params["um"])[:, None]
            out.update({"c_d": scale * force[..., 0], "c_l": scale * force[..., 1], "iterations": iters})
        if self.probes:
            u, _ = self.state()
            out["probes"] = self.case.probe_values(u)
        return out


def steps_for(case, t_end: float) -> int:
    """Number of steps of ``case.dt`` that reach ``t_end``."""
    return int(math.ceil(t_end / case.dt - 1e-9))
