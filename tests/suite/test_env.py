"""The general interface for driving a simulation from outside (fluidcraft.env.Env), on the reference layer.

Checks (CPU, float64): a composition's action space is what its setup declares; a step with an action equals the
composition's own twin stepped with that control, and a step without one equals the twin stepped without control;
unknown names and wrong shapes are refused; the heating of the heated-cylinder composition changes its temperature;
an Env of a plain reference step with two environments equals two single runs. An Env of a device module
(``Env.from_device``, here a stand-in module) hands each action to the module's setter and sets a name left out back
to no control.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.env import Env

CASES = Path(__file__).resolve().parents[2] / "cases"
LEAFLETS = CASES / "compose-two-leaflets" / "compose.toml"
HEAT = CASES / "compose-cylinder-heat" / "compose.toml"
needs_cases = pytest.mark.skipif(not LEAFLETS.exists(), reason="the example compositions under cases/ are not here")


def _fields(twin):
    return {k: np.stack([np.asarray(c) for c in f.data]) if isinstance(f.data, (tuple, list)) else np.asarray(f.data)
            for k, f in twin.fields().items() if f.kind != "mask"}


@needs_cases
def test_composition_env_equals_its_twin_under_the_same_controls():
    env = Env.from_composition(LEAFLETS, backend="reference")
    assert env.action_space == {"torque": (2,)}
    obs = env.reset(seed=3)
    twin = env.setup.reference(env.setup.initial(np.random.default_rng(3)))
    assert set(obs) >= {"u", "theta", "q", "torque"}
    for action in ({"torque": np.array([0.02, -0.03])}, {}):
        obs = env.step(action)
        twin.advance(action or None)
        want = _fields(twin)
        for k in ("u", "theta", "q", "torque"):
            assert np.array_equal(obs[k], want[k]), k
    with pytest.raises(ValueError, match="unknown action"):
        env.step({"force": np.zeros(2)})
    with pytest.raises(ValueError, match="needs shape"):
        env.step({"torque": np.zeros(3)})


@needs_cases
def test_heating_of_the_heated_cylinder():
    a = Env.from_composition(HEAT, backend="reference")
    assert a.action_space == {"source": ()}
    b = Env.from_composition(HEAT, backend="reference")
    a.reset(seed=1)
    b.reset(seed=1)
    ta = a.step({"source": 2.0})["T"]
    tb = b.step()["T"]
    interior = np.asarray(a.setup.th.free)
    assert float(np.min((ta - tb)[interior])) >= 0.0 and float(np.max((ta - tb)[interior])) > 0.0


def test_env_of_a_reference_step_with_two_environments():
    from fluidcraft.ref.hinged import initial_state

    import test_control as tc

    step = tc._hinged()
    state = initial_state(tc._grid(), [0.0], tc._initial())
    env = Env.from_step(step, state, lambda s: {"theta": s[2], "omega": s[3]}, n=2, control_steps=2)
    assert env.action_space == {"torque": (1,), "inflow": ()}
    env.reset()
    obs = env.step({"torque": np.array([[0.3], [-0.2]])})
    assert obs["theta"].shape == (2, 1)
    for e, tq in enumerate((0.3, -0.2)):
        single = Env.from_step(step, state, lambda s: {"theta": s[2], "omega": s[3]}, control_steps=2)
        single.reset()
        one = single.step({"torque": np.array([tq])})
        assert np.array_equal(obs["theta"][e], one["theta"]) and np.array_equal(obs["omega"][e], one["omega"])
    with pytest.raises(ValueError, match="leading axis"):
        env.step({"torque": np.array([0.3])})


# ----------------------------------------------------------------------------- a module of the CUDA layer

class _Module:
    """A stand-in for a device module: it records what the Env hands it."""

    made = 0

    def __init__(self, controls=None):
        _Module.made += 1
        self.controls = controls or {"force": (2,), "gait": "the shape of the gait state", "source": ()}
        self.calls, self.steps = [], 0

    def set_control(self, f):
        self.calls.append(("force", np.asarray(f).tolist()))

    def set_gait(self, r):
        self.calls.append(("gait", np.asarray(r).tolist()))

    def set_source(self, q):
        self.calls.append(("source", float(q)))

    def set_inflow(self, g):
        self.calls.append(("inflow", float(g)))

    def advance(self, n):
        self.steps += n
        self.calls.append(("advance", n))

    def state(self):
        return {"steps": np.asarray(self.steps), "u": (np.zeros(3), np.ones(3))}


def test_device_env_hands_each_action_to_its_setter():
    """Env.from_device: the action space is the module's declared controls; each action goes to its setter before
    the step; a name left out afterwards is set back to no control (zero force and source, gait at rate one)."""
    env = Env.from_device(_Module)
    assert env.action_space == {"force": (2,), "gait": None, "source": ()}
    env.reset()
    module = env._twins[0].module
    obs = env.step({"force": [0.1, -0.2], "gait": [1.5, 0.5]})
    assert module.calls == [("force", [0.1, -0.2]), ("gait", [1.5, 0.5]), ("advance", 1)]
    module.calls.clear()
    obs = env.step({"source": 0.3})
    assert module.calls == [("force", [0.0, 0.0]), ("gait", [1.0, 1.0]), ("source", 0.3), ("advance", 1)]
    module.calls.clear()
    obs = env.step()
    assert module.calls == [("source", 0.0), ("advance", 1)]
    assert int(obs["steps"]) == 3 and obs["u"].shape == (2, 3)
    with pytest.raises(ValueError, match="needs shape"):
        env.step({"force": [1.0]})


def test_device_env_builds_one_module_per_environment_and_reset():
    _Module.made = 0
    env = Env.from_device(_Module, n=2, control_steps=3)
    env.reset()
    assert _Module.made == 2                      # the probe is the first environment's module
    obs = env.step({"force": np.array([[0.1, 0.2], [0.3, 0.4]])})
    assert obs["steps"].tolist() == [3, 3]
    a, b = (t.module for t in env._twins)
    assert a.calls[0] == ("force", [0.1, 0.2]) and b.calls[0] == ("force", [0.3, 0.4])
    env.reset()
    assert _Module.made == 4


def test_device_env_refuses_what_it_cannot_hand_on():
    with pytest.raises(ValueError, match="no setter"):
        Env.from_device(lambda: _Module({"position": (3,)}))
    env = Env.from_device(lambda: _Module({"inflow": ()}))
    env.reset()
    env.step({"inflow": 0.5})
    with pytest.raises(ValueError, match="give it at every step"):
        env.step()
