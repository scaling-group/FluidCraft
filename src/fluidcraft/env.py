"""One interface for driving a simulation from outside, step by step: reinforcement learning, closed-loop control,
scripted inputs.

An :class:`Env` is built from a composition (``compose.toml``, the same description the L2 judge holds both layers to),
from any step of the reference layer that takes a control, or from any module of the CUDA layer that declares its
controls (``Rigid3D``, ``Flow3D``, ``Swim3D``, ``Deform3D``, ``Heat3D``). Its action space is what the simulation's parts declare
they take from outside (:mod:`fluidcraft.ref.control`): the force or torque on a rigid body, the torque about a
hinge, the motion of a body in prescribed motion, the gait of a deforming body, the inflow, the heating. The solver
computes everything else (the flow, the bodies' response, the temperature). No case has code of its own here.

>>> env = Env.from_composition("cases/compose-two-leaflets/compose.toml", backend="reference")
>>> env.action_space
{'torque': (2,)}
>>> obs = env.reset(seed=0)
>>> obs = env.step({"torque": np.array([0.01, -0.02])})      # held over control_steps solver steps
>>> obs["theta"], obs["torque"]                              # the hinge angles, the fluid's torque on them

An action names any subset of the action space; a name left out is no control for that step. With ``n > 1``
environments every action carries the environments on its leading axis and every observation does too.

Backends: ``"reference"`` runs the JAX reference layer (float64, any device, differentiable), ``"device"`` the CUDA
layer (the composition's device step, or a module given to :meth:`Env.from_device`: the actions go to its
``set_control``, ``set_inflow``, ``set_gait`` or ``set_source``). The L2 judge holds the two to each other under the same inputs (``examples/control/composition_lockstep.py``).
StepEnvs (this module) batches any controlled reference step with ``jax.vmap``.
"""

from __future__ import annotations

import numpy as np

BACKENDS = ("reference", "device")


class _StepTwin:
    """A step ``step(state, control) -> state`` (or ``-> (state, info)``) as a twin: ``advance(control)``, ``fields()``."""

    def __init__(self, step, state, observe):
        import jax

        self._step = jax.jit(step)
        self._state = state
        self._observe = observe

    def advance(self, control=None):
        import jax.numpy as jnp

        ctl = None if control is None else {k: jnp.asarray(np.asarray(v, dtype=np.float64)) for k, v in control.items()}
        out = self._step(self._state, ctl) if ctl is not None else self._step(self._state, None)
        self._state = out[0] if (isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict)) else out

    def fields(self):
        return {k: np.asarray(v) for k, v in self._observe(self._state).items()}


# the setter of a device module that takes each control (fluidcraft.ref.control)
SETTERS = {"force": "set_control", "torque": "set_control", "inflow": "set_inflow", "source": "set_source",
           "gait": "set_gait"}


class _DeviceTwin:
    """A module of the CUDA layer as a twin: each action goes to its setter (:data:`SETTERS`), then one step. The
    device holds a control until it is set again, so a name left out of a later action is set back to no control:
    zero force or torque, zero added source, the gait state at rate one (the time). An inflow, once given, has to be
    given at every step (the device does not keep the schedule it replaced)."""

    def __init__(self, module, observe):
        self.module, self._observe = module, observe
        self._held = {}

    def advance(self, control=None):
        m, control = self.module, dict(control or {})
        for name in [k for k in self._held if k not in control]:
            shape = self._held.pop(name)
            if name in ("force", "torque"):
                m.set_control(np.zeros(shape))
            elif name == "source":
                m.set_source(0.0)
            elif name == "gait":
                m.set_gait(np.ones(shape))
            else:
                raise ValueError(f"the device keeps the last {name!r}; give it at every step once it is set")
        for name, value in control.items():
            v = np.asarray(value, dtype=np.float64)
            getattr(m, SETTERS[name])(v)
            self._held[name] = v.shape
        m.advance(1)

    def fields(self):
        out = self._observe(self.module)
        if not isinstance(out, dict):
            raise TypeError("observe(module) must return a dict of named arrays")
        return {k: (tuple(np.asarray(c) for c in v) if isinstance(v, (tuple, list)) else np.asarray(v))
                for k, v in out.items()}


def _module_state(module):
    s = module.state()
    if isinstance(s, dict):
        return s
    if isinstance(s, tuple) and len(s) == 2:        # (u, phi): Flow3D, Deform3D
        return {"u": s[0], "phi": s[1]}
    raise TypeError(f"{type(module).__name__}.state(): give observe")


class Env:
    """``n`` environments of one simulation driven from outside (see the module text).

    Build one with :meth:`from_composition`, :meth:`from_step` or :meth:`from_device`. ``control_steps`` solver steps run per
    :meth:`step`, the action held over them.
    """

    def __init__(self, make_twin, action_space: dict, n: int = 1, control_steps: int = 1, initial=None):
        if int(n) < 1 or int(control_steps) < 1:
            raise ValueError("n and control_steps must be at least 1")
        self._make_twin, self._initial = make_twin, initial
        self.action_space = dict(action_space)
        self.n, self.control_steps = int(n), int(control_steps)
        self._twins = None
        self.steps = 0

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_composition(cls, manifest, backend: str = "reference", n: int = 1, control_steps: int = 1) -> "Env":
        """The composition of ``manifest`` (a ``compose.toml``): its setup's ``control_spec()`` is the action space,
        its reference or device twin steps it, its fields are the observations."""
        from .harness.compose import manifest as mf
        from .harness.compose.evidence import _setup_of

        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        setup = _setup_of(mf.load(manifest))
        spec = setup.control_spec() if hasattr(setup, "control_spec") else {}
        make = setup.reference if backend == "reference" else setup.device
        env = cls(make, spec, n=n, control_steps=control_steps, initial=setup.initial)
        env.setup, env.backend = setup, backend
        return env

    @classmethod
    def from_step(cls, step, state, observe, n: int = 1, control_steps: int = 1, controls=None) -> "Env":
        """Any reference step ``step(state, control) -> state`` from ``state``; its ``controls`` attribute (or
        ``controls``) is the action space; ``observe(state) -> {name: array}`` the observations."""
        spec = dict(controls if controls is not None else getattr(step, "controls", {}))
        spec = {k: (v if isinstance(v, tuple) else None) for k, v in spec.items()}   # None: the step checks the shape
        env = cls(lambda s: _StepTwin(step, s, observe), spec, n=n, control_steps=control_steps,
                  initial=lambda rng: state)
        env.backend = "reference"
        return env

    @classmethod
    def from_device(cls, make, observe=None, n: int = 1, control_steps: int = 1) -> "Env":
        """Any module of the CUDA layer: ``make()`` builds one, its start state set (called once per environment at
        every :meth:`reset`); its ``controls`` are the action space; ``observe(module) -> {name: array}`` the
        observations (default: its ``state()``)."""
        probe = make()
        spec = {k: (v if isinstance(v, tuple) else None) for k, v in dict(probe.controls).items()}
        unknown = sorted(set(spec) - set(SETTERS))
        if unknown:
            raise ValueError(f"{type(probe).__name__} declares controls {unknown} that no setter takes")
        observe = observe or _module_state
        first = [probe]

        def twin(_state):
            module = first.pop() if first else make()
            return _DeviceTwin(module, observe)

        env = cls(twin, spec, n=n, control_steps=control_steps, initial=lambda rng: None)
        env.backend = "device"
        return env

    # ------------------------------------------------------------------ the loop

    def reset(self, seed: int = 0, state=None):
        """Every environment from ``state`` (default: the composition's start state of ``seed + e`` for environment
        ``e``); the observations."""
        if state is None and self._initial is None:
            raise ValueError("no start state: give state")
        states = [state if state is not None else self._initial(np.random.default_rng(int(seed) + e))
                  for e in range(self.n)]
        self._twins = [self._make_twin(s) for s in states]
        self.steps = 0
        return self._observe()

    def step(self, action=None):
        """Advance ``control_steps`` solver steps with ``action`` (a dict, any subset of the action space) held over
        them; the observations after them."""
        if self._twins is None:
            raise RuntimeError("call reset() first")
        controls = self._split(action or {})
        for _ in range(self.control_steps):
            for twin, ctl in zip(self._twins, controls):
                twin.advance(ctl if ctl else None)
        self.steps += self.control_steps
        return self._observe()

    # ------------------------------------------------------------------ helpers

    def _split(self, action: dict) -> list:
        unknown = sorted(set(action) - set(self.action_space))
        if unknown:
            raise ValueError(f"unknown action {unknown}; this simulation takes {sorted(self.action_space)}")
        out = [{} for _ in range(self.n)]
        for name, value in action.items():
            if value is None:
                continue
            a = np.asarray(value, dtype=np.float64)
            if not np.all(np.isfinite(a)):
                raise ValueError(f"action {name!r} is not finite")
            shape = self.action_space[name]
            if self.n == 1:
                per = [a]
            else:
                if a.ndim == 0 or a.shape[0] != self.n:
                    raise ValueError(f"action {name!r}: the {self.n} environments on the leading axis, got {a.shape}")
                per = list(a)
            for e, v in enumerate(per):
                if isinstance(shape, tuple) and v.shape != shape and not (name == "inflow" and v.shape == (2,)):
                    raise ValueError(f"action {name!r} needs shape {shape}, got {v.shape}")
                out[e][name] = v
        return out

    def _observe(self) -> dict:
        per = []
        for twin in self._twins:
            fields = twin.fields()
            obs = {}
            for name, f in fields.items():
                kind = getattr(f, "kind", None)
                if kind == "mask":
                    continue
                data = getattr(f, "data", f)
                obs[name] = np.stack([np.asarray(c) for c in data]) if isinstance(data, (tuple, list)) \
                    else np.asarray(data)
            per.append(obs)
        if self.n == 1:
            return per[0]
        return {k: np.stack([o[k] for o in per]) for k in per[0]}


# --------------------------------------------------------------------------- environments

def _keep_int(x, old):
    """``x`` with the dtype of ``old`` where both are integers (a scan carry keeps its types: steps return CG counts as
    int64 under x64 where the start may hold int32); any other leaf as it is, so a type change shows as an error."""
    import jax.numpy as jnp

    x, old = jnp.asarray(x), jnp.asarray(old)
    if jnp.issubdtype(x.dtype, jnp.integer) and jnp.issubdtype(old.dtype, jnp.integer):
        return x.astype(old.dtype)
    return x


def _float64(x, numbers: bool = False):
    """Floating leaves in float64; with ``numbers`` integer leaves too (a control: one compiled program)."""
    import jax.numpy as jnp

    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.floating) or (numbers and jnp.issubdtype(x.dtype, jnp.integer)):
        return x.astype(jnp.float64)
    return x


def _per_env(tree, n: int, what: str, numbers: bool = False):
    """Every leaf with ``n`` on its leading axis. A scalar is the same in every environment; any other leaf must
    already have ``n`` on its leading axis (one entry per environment): a shared vector or field is not guessed
    from its shape, it is passed broadcast (``np.broadcast_to(v, (n,) + v.shape)``)."""
    import jax
    import jax.numpy as jnp

    def one(x):
        x = _float64(x, numbers)
        if x.ndim == 0:
            return jnp.broadcast_to(x, (n,))
        if x.shape[0] != n:
            raise ValueError(f"StepEnvs: every non-scalar leaf of {what} needs the {n} environments on its leading "
                             f"axis, got shape {x.shape} (broadcast a shared value first)")
        return x
    return jax.tree_util.tree_map(one, tree)


def _shared(tree, n: int):
    """Every leaf repeated over ``n`` environments (a state shared at a reset)."""
    import jax
    import jax.numpy as jnp

    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(_float64(x), (n,) + jnp.shape(x)), tree)


class StepEnvs:
    """``n`` environments of any controlled reference step, marched together with ``jax.vmap`` on one device.

    ``make(params) -> step`` builds the step of one environment from its parameters (a pytree; traced, so a
    viscosity, an amplitude or a shape parameter may differ between environments), with
    ``step(state, control) -> (state, obs)``: one solver step under ``control`` (a pytree, held over the step;
    :mod:`fluidcraft.ref.control` lists what the reference steps take) and what to observe after it.
    :meth:`step` holds one control over ``control_steps`` solver steps and returns the observations of every
    step, ``(n, control_steps, ...)`` per leaf.

    Parameters and controls: a scalar leaf is the same in every environment; every other leaf has the ``n``
    environments on its leading axis (nothing is guessed from shapes). The state at :meth:`reset` is shared by all
    environments, or per environment with ``per_env=True``. Floating leaves are taken in float64, the precision of
    the reference layer. One compiled program serves every control and every parameter value.

    >>> envs = StepEnvs(make, n=64, control_steps=10)
    >>> envs.reset(state0, params={"nu": np.linspace(0.01, 0.02, 64)})
    >>> obs = envs.step({"torque": torques})          # (64, 1): one torque per environment, held for 10 steps
    >>> envs.reset_where(done, state0)                # the environments where done is True start again
    """

    def __init__(self, make, n: int, control_steps: int = 1):
        import jax

        if int(n) < 1:
            raise ValueError(f"need at least one environment, got n={n}")
        if int(control_steps) < 1:
            raise ValueError(f"control_steps must be at least 1, got {control_steps}")
        self.make, self.n, self.control_steps = make, int(n), int(control_steps)
        self.params = None
        self._state = None
        k = self.control_steps

        def march(state, control, params):
            step = make(params)

            def body(carry, _):
                new, obs = step(carry, control)
                return jax.tree_util.tree_map(_keep_int, new, carry), obs

            return jax.lax.scan(body, state, None, length=k)

        self._march = jax.jit(jax.vmap(march))

    def reset(self, state, params=None, per_env: bool = False) -> None:
        """Every environment to ``state`` (shared; with ``per_env``, ``n`` states on the leading axis) with ``params``."""
        self._state = _per_env(state, self.n, "the state") if per_env else _shared(state, self.n)
        self.params = _per_env({} if params is None else params, self.n, "params")

    def reset_where(self, mask, state, params=None, per_env: bool = False) -> None:
        """The environments where ``mask`` (``(n,)`` booleans) is True to ``state`` (and ``params`` if given); the
        others keep theirs."""
        import jax
        import jax.numpy as jnp

        if self._state is None:
            raise RuntimeError("call reset() first")
        mask = jnp.asarray(mask, dtype=bool)
        if mask.shape != (self.n,):
            raise ValueError(f"reset_where: mask needs shape ({self.n},), got {mask.shape}")

        def pick(new, old):
            m = mask.reshape((self.n,) + (1,) * (old.ndim - 1))
            return jnp.where(m, new.astype(old.dtype), old)

        fresh = _per_env(state, self.n, "the state") if per_env else _shared(state, self.n)
        self._state = jax.tree_util.tree_map(pick, fresh, self._state)
        if params is not None:
            self.params = jax.tree_util.tree_map(pick, _per_env(params, self.n, "params"), self.params)

    def step(self, control=None):
        """Advance ``control_steps`` solver steps under ``control``; the observations of every step."""
        if self._state is None:
            raise RuntimeError("call reset() first")
        control = {} if control is None else control
        control = {k: v for k, v in control.items() if v is not None} if isinstance(control, dict) else control
        self._state, obs = self._march(self._state, _per_env(control, self.n, "the control", numbers=True), self.params)
        return obs

    def healthy(self) -> np.ndarray:
        """``(n,)``: True where every floating value of the environment's state is finite."""
        import jax
        import jax.numpy as jnp

        if self._state is None:
            raise RuntimeError("call reset() first")
        ok = jnp.ones(self.n, dtype=bool)
        for x in jax.tree_util.tree_leaves(self._state):
            if jnp.issubdtype(x.dtype, jnp.floating):
                ok = ok & jnp.all(jnp.isfinite(x.reshape(self.n, -1)), axis=1)
        return np.asarray(ok)

    @property
    def state(self):
        """The states of every environment, ``n`` on the leading axis of every leaf."""
        return self._state
