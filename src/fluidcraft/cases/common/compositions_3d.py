"""Two L2 compositions on the 3D CUDA core and their reference-layer twins (``cases/compose-*/compose.toml``).

* :func:`cylinder_heat`: a closed box with a heated solid cylinder (axis along 2, through the box) that the flow
  sees as a fixed immersed body (``Flow3D(imm=...)``) and the temperature as a conjugate solid with a heat source
  (:func:`fluidcraft.ref.conjugate_heat.coefficients`); the bottom wall heated and the top wall cooled by given fluxes,
  the other walls adiabatic; the Boussinesq force of the temperature on the flow (``Heat3D(flow=core,
  buoyancy=...)``). Reference twin: :func:`fluidcraft.ref.buoyancy.make_step` over
  :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` and :func:`fluidcraft.ref.heat.make_stages`.
* :func:`two_leaflets`: two boxes hinged about fixed axes in a channel (inflow, convective outflow), one unknown
  each (``Rigid3D(bodies=[...])``). Reference twin: :func:`fluidcraft.ref.hinged.make_hinged_step`. With
  ``control_torque > 0`` the judge draws a torque per hinge and step (:mod:`fluidcraft.ref.control`;
  ``Rigid3D.set_control`` on the device, the step's ``control`` on the reference).

The parameters come from the manifest (``[composition].params`` and each module's ``args``). Three parameters
build deliberately wrong compositions for the gate's negative checks: ``device_buoyancy = false`` leaves the heat
coupling out of the device composition while the manifest and the reference keep it; ``reference_order =
"after"`` moves the temperature of the reference twin behind the flow step (both of its stages read the
end-of-step velocity and both flow stages the start temperature), a module in the wrong slot of the reference
composition.
"""

from __future__ import annotations

import numpy as np

NU = 0.01
DT = 0.01
KAPPA = 0.02


def _cylinder(cx: float, cy: float, r: float):
    """A cylinder along axis 2 through the whole box, ``d > 0`` in the fluid."""
    def sdf(points):
        dx, dy = np.asarray(points[0]) - cx, np.asarray(points[1]) - cy
        q = np.hypot(dx, dy)
        qs = np.where(q > 0.0, q, 1.0)
        return q - r, (dx / qs, dy / qs, np.zeros_like(q))
    return sdf


def _at_rest(points):
    return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)


def _module_args(comp, cls: str) -> dict:
    m = comp.module(cls)
    return {} if m is None else dict(m.args)


# --------------------------------------------------------------------------------------------- cylinder + heat


class _HeatDevice:
    def __init__(self, s, state):
        from fluidcraft.cuda import step3d as c3
        from fluidcraft.cuda import heat3d as h3d

        self.s = s
        buoy = s.device_buoyancy
        self.core = c3.Flow3D(s.grid, NU, DT, s.fbc, convection=s.convection, outflow="weighted", imm=s.imm,
                              force="fields" if buoy else None, prepare=False, mg_dtype=np.float64)
        self.temp = h3d.Heat3D(s.grid, s.tbc, s.th, DT, flow=self.core, scheme=s.tscheme,
                               buoyancy=s.buoyancy if buoy else None)
        self.core.set_state(state["u"])
        self.temp.set_state(state["T"])
        self.controlled = False

    def advance(self, control=None):
        source = None if control is None else control.get("source")
        if control is not None and set(control) - {"source"}:
            raise ValueError(f"cylinder-heat device twin: unknown control {sorted(set(control) - {'source'})}")
        # the device keeps a heating until it is set again; the reference takes one per step
        if source is not None:
            self.temp.set_source(source)
            self.controlled = True
        elif self.controlled:
            self.temp.set_source(0.0)
            self.controlled = False
        self.core.advance(1)

    def fields(self):
        from fluidcraft.harness.compose.lockstep import Field

        u, phi = self.core.state()
        return {"u": Field("velocity", u), "phi": Field("potential", phi, self.s.live),
                "T": Field("temperature", np.asarray(self.temp.state()), self.s.interior),
                "live": Field("mask", self.s.live)}

    def iterations(self):
        h = self.core.history(1)
        t = self.temp.history()
        heat = [int(t[-1][0]), int(t[-1][3])] if len(t) else [0, 0]
        return [int(h["iters1"][0]), int(h["iters2"][0])] + heat

    def recipe(self):
        return self.core.recipe()


class _HeatReference:
    def __init__(self, s, state):
        import jax
        import jax.numpy as jnp

        from fluidcraft.ref import boundary as bd
        from fluidcraft.ref import buoyancy as by
        from fluidcraft.ref import heat

        self.s = s
        self.flow = bd.make_bounded_immersed_step(s.grid, NU, DT, s.fbc, convection=s.convection, tol=1e-10,
                                                  outflow="weighted", prescribed="kept")
        self.stages = heat.make_stages(s.grid, s.tbc, s.th, DT, scheme=s.tscheme, tol=1e-10, maxiter=200)
        self.force = by.face_force(s.grid, *s.buoyancy)
        coupled = by.make_step(self.flow, self.stages, self.force)

        def step(u, phi, t, imm, control=None):
            u, phi, t, info = coupled(u, phi, t, imm, control=control)
            return u, phi, t, info["flow"]["iterations"], info["heat_iterations"]

        self.step = jax.jit(step)
        self.after = jax.jit(self._after)
        self.u = tuple(jnp.asarray(a) for a in state["u"])
        self.phi = jnp.zeros(s.grid.shape)
        self.t = jnp.asarray(state["T"])
        self.its = [0, 0, 0, 0]

    def _after(self, u, phi, t, imm):
        """Deliberately wrong: the temperature after the flow step (both flow stages forced by the start
        temperature, both temperature stages reading the end-of-step velocity)."""
        a = self.force(self.stages["hold"](t))
        u, phi, st = self.flow(u, phi, imm, "mg", force=(a, a))
        _, carry = self.stages["first"](t, u)
        t, hits = self.stages["second"](carry, u)
        return u, phi, t, st["iterations"], hits

    def advance(self, control=None):
        import jax.numpy as jnp

        s = self.s
        if s.reference_order == "after":
            if control is not None:
                raise ValueError("the deliberately wrong composition takes no control")
            self.u, self.phi, self.t, its, hits = self.after(self.u, self.phi, self.t, s.imm)
            self.its = [int(k) for k in np.asarray(its)] + [int(k) for k in np.asarray(hits)]
            return
        ctl = None if control is None else {k: None if v is None else jnp.asarray(np.asarray(v, dtype=np.float64))
                                            for k, v in control.items()}
        self.u, self.phi, self.t, its, hits = self.step(self.u, self.phi, self.t, s.imm, ctl)
        self.its = [int(k) for k in np.asarray(its)] + [int(k) for k in np.asarray(hits)]

    def fields(self):
        from fluidcraft.harness.compose.lockstep import Field

        return {"u": Field("velocity", tuple(np.asarray(a) for a in self.u)),
                "phi": Field("potential", np.asarray(self.phi), self.s.live),
                "T": Field("temperature", np.asarray(self.t), self.s.interior),
                "live": Field("mask", self.s.live)}

    def iterations(self):
        return list(self.its)


class CylinderHeat3D:
    """The setup of the composition ``cylinder-heat-buoyancy`` (see the module docstring)."""

    def __init__(self, comp):
        from fluidcraft.ref import boundary as bd
        from fluidcraft.ref import conjugate_heat, heat
        from fluidcraft.ref.bdim import measure
        from fluidcraft.ref.grid import Grid
        from fluidcraft.ref.poisson import dead_cells

        p = dict(comp.params)
        args = _module_args(comp, "heat3d.Heat3D")
        n = int(p.get("cells", 28))
        ghost = int(p.get("ghost", 2))
        self.grid = Grid.bounded((n, n, n), 1.0 / n, periodic=(False,) * 3, ghost=(ghost,) * 3)
        self.fbc = tuple((bd.Side("wall"), bd.Side("wall")) for _ in range(3))
        q = float(p.get("wall_flux", 0.5))
        self.tbc = ((heat.Side("flux", 0.0), heat.Side("flux", 0.0)),
                    (heat.Side("flux", q), heat.Side("flux", -q)),
                    (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
        cx, cy, r = (float(v) for v in p.get("cylinder", (0.5, 0.4, 0.15)))
        sdf = _cylinder(cx, cy, r)
        self.sdf = sdf                       # the body, for the setup preview (fluidcraft preview)
        source = np.where(np.asarray(sdf(self.grid.centres())[0]) < 0.0, float(p.get("source", 4.0)), 0.0)
        self.th = conjugate_heat.coefficients(self.grid, self.tbc, sdf, kf=KAPPA, ks=KAPPA * float(p.get("ratio", 10.0)),
                                         cf=1.0, cs=float(p.get("cs", 2.0)), source=source)
        self.imm = measure(self.grid, sdf, _at_rest, 1.0)
        self.live = ~np.asarray(dead_cells(bd.poisson_weights(self.imm, self.grid)))
        self.interior = np.asarray(self.grid.cell_mask())
        self.convection = str(p.get("convection", "quick"))
        self.tscheme = str(args.get("scheme", "limited"))
        self.buoyancy = (tuple(float(g) for g in p.get("gravity", (0.0, -1.0, 0.0))), float(p.get("beta", 1.0)),
                         float(p.get("t_ref", 0.5)))
        self.coupled = bool(args.get("buoyancy", False))
        self.device_buoyancy = bool(p.get("device_buoyancy", self.coupled))
        self.reference_order = str(p.get("reference_order", "coupled"))
        if not self.coupled:
            raise ValueError("this setup composes the temperature with buoyancy (args.buoyancy = true)")
        self.amplitude = float(p.get("noise", 0.1))

    def initial(self, rng) -> dict:
        import jax.numpy as jnp

        from fluidcraft.harness.compose.lockstep import noise
        from fluidcraft.ref import boundary as bd

        shape = self.grid.shape
        u = [noise(rng, shape, self.amplitude) for _ in range(3)]
        u = bd.make_fill(self.grid, self.fbc)(tuple(jnp.asarray(a) for a in u))
        x = self.grid.centres()
        t = 0.5 + 0.2 * np.cos(np.pi * np.asarray(x[0])) * np.sin(np.pi * np.asarray(x[1])) + noise(rng, shape, 0.05)
        t = np.where(self.interior, t, 0.0)
        return {"u": tuple(np.asarray(a) for a in u), "T": t}

    def control_spec(self) -> dict:
        """The inputs this composition takes from outside, name -> shape: the heating of the free cells
        (:mod:`fluidcraft.ref.control`, ``source``; the device's ``Heat3D.set_source``)."""
        return {"source": ()}

    def device(self, state):
        return _HeatDevice(self, state)

    def reference(self, state):
        return _HeatReference(self, state)

    def context(self) -> dict:
        return {"grid": self.grid, "dt": DT, "fbc": self.fbc, "tbc": self.tbc, "th": self.th}


def cylinder_heat(comp):
    return CylinderHeat3D(comp)


# --------------------------------------------------------------------------------------------- two hinged bodies

DT_RIGID = 0.005
H_RIGID = 1.0 / 30.0


def _inflow(p):
    return (1.0 + 0.2 * np.sin(2.0 * p[1]) * np.cos(p[2]), 0.05 * np.cos(p[2]) + 0.0 * p[0], 0.03 * np.sin(p[1]))


def body_spec(b: dict) -> dict:
    """A body of the manifest (``kind`` and the arguments of its constructor in :mod:`fluidcraft.cuda.rigid3d`)."""
    from fluidcraft.cuda import rigid3d as r3

    kw = {k: v for k, v in b.items() if k != "kind"}
    if b["kind"] == "hinged_box":
        return r3.hinged_box(**kw)
    if b["kind"] == "sphere":
        return r3.sphere(**kw)
    raise ValueError(f"body kind {b['kind']!r}: this setup takes hinged_box and sphere")


class _RigidDevice:
    def __init__(self, s, state):
        from fluidcraft.cuda.rigid3d import Rigid3D

        self.s = s
        self.dev = Rigid3D(s.grid, NU, DT_RIGID, s.bc, bodies=s.specs, convection=s.convection, mg_dtype=np.float64)
        self.dev.set_state(state["u"], theta=list(s.theta0))
        self.prev = (np.asarray(s.theta0, dtype=np.float64), np.zeros(len(s.specs)))
        self.controlled = False

    def advance(self, control=None):
        b = self.dev.body()
        self.prev = (np.asarray(b["theta"], dtype=np.float64), np.asarray(b["q"], dtype=np.float64))
        # the device keeps a control until it is set again; the reference takes one per step
        torque = None if control is None else control.get("torque")
        if control is not None and set(control) - {"torque"}:
            raise ValueError(f"two-leaflets device twin: unknown control {sorted(set(control) - {'torque'})}")
        if torque is not None:
            self.dev.set_control(torque)
            self.controlled = True
        elif self.controlled:
            self.dev.set_control(np.zeros(len(self.s.specs)))
            self.controlled = False
        self.dev.advance(1)

    def fields(self):
        from fluidcraft.harness.compose.lockstep import Field

        u, phi = self.dev.state()
        b = self.dev.body()
        live, linked = self.s.masks(*self.prev)
        return {"u": Field("velocity", u), "phi": Field("potential", phi, linked),
                "theta": Field("body", np.asarray(b["theta"])), "q": Field("body", np.asarray(b["q"])),
                "torque": Field("body", np.asarray(b["force"])), "live": Field("mask", live)}

    def iterations(self):
        return [int(v) for v in np.asarray(self.dev.history(1)["iters"][0]).ravel()]

    def recipe(self):
        return self.dev.recipe()


class _RigidReference:
    def __init__(self, s, state):
        import jax
        import jax.numpy as jnp

        from fluidcraft.cuda.rigid3d import body_sdf
        from fluidcraft.ref.hinged import Hinge, initial_state, make_hinged_step

        self.s = s
        hinges = [Hinge(body_sdf(b), tuple(b["hinge"]), tuple(b["axis"]), b["density_ratio"],
                        lower=b["lower"] if b["lower"] > -1e299 else None,
                        upper=b["upper"] if b["upper"] < 1e299 else None) for b in s.specs]
        self.step = jax.jit(make_hinged_step(s.grid, NU, DT_RIGID, hinges, None, s.bc, convection=s.convection,
                                             outflow="weighted", prescribed="kept"))
        self.st = initial_state(s.grid, list(s.theta0), tuple(jnp.asarray(a) for a in state["u"]))
        self.prev = (np.asarray(s.theta0, dtype=np.float64), np.zeros(len(s.specs)))

    def advance(self, control=None):
        self.prev = (np.asarray(self.st[2], dtype=np.float64), np.asarray(self.st[3], dtype=np.float64))
        if control is None:
            self.st = self.step(self.st)
        else:
            import jax.numpy as jnp

            self.st = self.step(self.st, {k: None if v is None else jnp.asarray(np.asarray(v, dtype=np.float64))
                                          for k, v in control.items()})

    def fields(self):
        from fluidcraft.harness.compose.lockstep import Field

        live, linked = self.s.masks(*self.prev)
        return {"u": Field("velocity", tuple(np.asarray(a) for a in self.st[0])),
                "phi": Field("potential", np.asarray(self.st[1]), linked),
                "theta": Field("body", np.asarray(self.st[2])), "q": Field("body", np.asarray(self.st[3])),
                "torque": Field("body", np.asarray(self.st[4]["torque"])), "live": Field("mask", live)}

    def iterations(self):
        return [int(v) for v in np.asarray(self.st[4]["cg"]).ravel()]


class TwoLeaflets3D:
    """The setup of the composition ``two-hinged-leaflets`` (see the module docstring)."""

    def __init__(self, comp):
        from fluidcraft.ref import boundary as bd
        from fluidcraft.ref.grid import Grid

        p = dict(comp.params)
        args = _module_args(comp, "rigid3d.Rigid3D")
        cells = tuple(int(c) for c in p.get("cells", (62, 30, 30)))
        self.grid = Grid.bounded(cells, H_RIGID, ghost=(1, 1, 1))
        self.bc = ((bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
                   (bd.Side("wall"), bd.Side("wall")), (bd.Side("slip"), bd.Side("slip")))
        self.specs = [body_spec(b) for b in args.get("bodies", [])]
        if len(self.specs) != 2 or any(s["shape"] != 1 for s in self.specs):
            raise ValueError("this setup composes two hinged bodies")
        self.theta0 = [float(s.get("angle", 0.0)) for s in self.specs]
        self.convection = str(p.get("convection", "quick"))
        self.amplitude = float(p.get("noise", 0.02))
        # a torque from outside on every hinge at every step (params control_torque > 0), drawn by the judge
        self.control_torque = float(p.get("control_torque", 0.0))
        self.controls = self._controls if self.control_torque > 0.0 else None

    def masks(self, theta, q):
        """The live cells and the linked live cells (largest face weight at least 1e-6) of the stage-2 geometry,
        the hinge angles ``theta + dt q`` clamped to the stops."""
        from fluidcraft.cuda.rigid3d import immersion_of
        from fluidcraft.ref import boundary as bd
        from fluidcraft.ref.poisson import dead_cells

        th = [min(max(float(t) + DT_RIGID * float(v), s["lower"]), s["upper"])
              for t, v, s in zip(theta, q, self.specs)]
        mu = bd.poisson_weights(immersion_of(self.grid, self.specs, th), self.grid)
        live = ~np.asarray(dead_cells(mu))
        m = [np.asarray(x) for x in mu]
        wmax = np.maximum.reduce([np.maximum(x, np.roll(x, -1, axis=d)) for d, x in enumerate(m)])
        return live, live & (wmax >= 1e-6)

    def control_spec(self) -> dict:
        """The inputs this composition takes from outside, name -> shape: a torque about each hinge (over rho_f)."""
        return {"torque": (len(self.specs),)}

    def _controls(self, rng, steps: int) -> list:
        """One torque per hinge and step, uniform in +-control_torque (over rho_f)."""
        a = self.control_torque
        return [{"torque": rng.uniform(-a, a, size=len(self.specs))} for _ in range(int(steps))]

    def initial(self, rng) -> dict:
        import jax.numpy as jnp

        from fluidcraft.harness.compose.lockstep import noise
        from fluidcraft.ref import boundary as bd

        shape = self.grid.shape
        u = [(np.ones(shape) if d == 0 else np.zeros(shape)) + noise(rng, shape, self.amplitude) for d in range(3)]
        u = bd.make_fill(self.grid, self.bc)(tuple(jnp.asarray(a) for a in u))
        return {"u": tuple(np.asarray(a) for a in u)}

    def device(self, state):
        return _RigidDevice(self, state)

    def reference(self, state):
        return _RigidReference(self, state)

    def context(self) -> dict:
        return {"grid": self.grid, "dt": DT_RIGID, "fbc": self.bc,
                "limits": [(s["lower"] if s["lower"] > -1e299 else None, s["upper"] if s["upper"] < 1e299 else None)
                           for s in self.specs]}


def two_leaflets(comp):
    return TwoLeaflets3D(comp)
