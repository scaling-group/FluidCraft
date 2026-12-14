"""Saved states and restarts on another grid (fluidcraft.restart): round trip, interpolation order, the projected
start, the refusals, and a cylinder started from a coarse state."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft import frames, restart
from fluidcraft.cases.bodies import cylinder_re100_2d
from fluidcraft.harness import knobs
from fluidcraft.ref.bdim import measure

BOX = dict(lu=4.0, ld=8.0, height=8.0)


def _field(grid, d, f):
    return f(*grid.faces(d))


def _save(tmp_path, grid, u, meta, t=3.0, name="state.npz"):
    saver = restart.Saver(tmp_path / name)
    arrays = dict({f"u{d}": np.asarray(c) for d, c in enumerate(u)}, **restart.grid_arrays(grid))
    saver.save(arrays, meta, t)
    assert saver.close() is None
    return tmp_path / name


def test_round_trip_on_the_same_grid_is_bit_for_bit(tmp_path):
    grid = cylinder_re100_2d.configure("fixed", 4, **BOX)["grid"]
    rng = np.random.default_rng(1)
    u = tuple(rng.normal(size=grid.shape) for _ in range(2))
    path = _save(tmp_path, grid, u, {"case": "B18"})
    arrays, meta = restart.load(path)
    assert meta["case"] == "B18" and meta["t"] == 3.0 and float(arrays["t"]) == 3.0
    back = restart.velocity_onto(arrays, grid)
    assert all(np.array_equal(a, b) for a, b in zip(back, u))
    assert not list(tmp_path.glob("*.tmp*"))


def test_coarse_to_fine_interpolation_is_second_order():
    def f(x, y):
        return np.sin(0.7 * x) * np.cos(0.5 * y)

    fine = cylinder_re100_2d.configure("fixed", 16, **BOX)["grid"]
    errors = []
    for d_cells in (4, 8):
        g = cylinder_re100_2d.configure("fixed", d_cells, **BOX)["grid"]
        arrays = dict({f"u{d}": _field(g, d, f) for d in range(2)}, **restart.grid_arrays(g))
        u = restart.velocity_onto(arrays, fine)
        inner = fine.cell_mask()
        errors.append(max(float(np.max(np.abs(u[d] - _field(fine, d, f))[inner])) for d in range(2)))
    order = np.log2(errors[0] / errors[1])
    assert 1.8 < order < 2.3, (errors, order)


def test_the_projected_start_is_divergence_free():
    setup = cylinder_re100_2d.configure("fixed", 4, **BOX)
    grid = setup["grid"]
    xc = setup["centre"]
    rng = np.random.default_rng(2)
    u = tuple(1.0 * (d == 0) + 0.3 * rng.normal(size=grid.shape) for d in range(2))
    imm = measure(grid, lambda p: cylinder_re100_2d.cylinder_sdf(p, xc), lambda p: tuple(jnp.zeros_like(p[0]) for _ in p), 1.0)
    assert restart.live_divergence(u, grid, imm) > 1e-2
    v = restart.project_start(u, grid, cylinder_re100_2d.boundary_conditions(), imm, tol=1e-12)
    assert restart.live_divergence(v, grid, imm) < 1e-9


def test_a_state_of_another_box_or_body_is_refused(tmp_path):
    setup = cylinder_re100_2d.configure("fixed", 4, **BOX)
    other = cylinder_re100_2d.configure("fixed", 4, lu=4.0, ld=10.0, height=8.0)
    u = tuple(np.zeros(other["grid"].shape) for _ in range(2))
    path = _save(tmp_path, other["grid"], u, cylinder_re100_2d._state_meta(other))
    with pytest.raises(restart.RestartMismatch, match="box differs"):
        cylinder_re100_2d.start_state(setup, path)
    path = _save(tmp_path, setup["grid"], u, dict(cylinder_re100_2d._state_meta(setup), case="sphere_3d.run"), name="sphere.npz")
    with pytest.raises(restart.RestartMismatch, match="case"):
        cylinder_re100_2d.start_state(setup, path)
    meta = dict(cylinder_re100_2d._state_meta(setup), body={"cylinder": 2.0})
    path = _save(tmp_path, setup["grid"], u, meta, name="body.npz")
    with pytest.raises(restart.RestartMismatch, match="body differs"):
        cylinder_re100_2d.start_state(setup, path)


def test_variables_are_declared_and_unsupported_cases_refuse(monkeypatch):
    assert set(restart.ENV_NAMES) <= set(knobs.PROCESS_ENV)
    monkeypatch.setenv(restart.ENV_INIT, "x.npz")
    with pytest.raises(RuntimeError, match="no restart yet"):
        restart.refuse_unsupported("schaefer_turek_2d.run")
    monkeypatch.setenv(restart.ENV_INIT_TIME, "zero")
    assert restart.init_time(7.0) == 0.0
    monkeypatch.delenv(restart.ENV_INIT_TIME)
    assert restart.init_time(7.0) == 7.0


def test_a_fine_cylinder_from_a_coarse_state_sheds_at_once(monkeypatch, tmp_path):
    """The coarse grid (D/h 4) runs until it sheds; the fine grid (D/h 8) from its state carries the lift
    oscillation from its first period, where a cold start has none yet. History and checkpoints are written."""
    state = tmp_path / "coarse.npz"
    monkeypatch.setenv(restart.ENV_OUT, str(state))
    monkeypatch.setenv(restart.ENV_EVERY, "10")
    monkeypatch.setenv(frames.ENV_DIR, str(tmp_path / "frames"))
    coarse = cylinder_re100_2d.configure("fixed", 4, **BOX)
    cylinder_re100_2d.simulate(coarse, t_fixed=45.0, t_free=0.0, chunk=50, snapshot=False, name="d4")
    _, meta = restart.load(state)
    assert meta["case"] == cylinder_re100_2d._state_meta(coarse)["case"] and meta["t"] == pytest.approx(45.0)
    history = json.loads((tmp_path / "frames" / "history.json").read_text())
    series = history["series"][0]
    assert series["group"] == "d4" and len(series["t"]) == len(series["C_D"]) == len(series["C_L"]) > 10
    # every row, thinned to whole multiples of the interval, each force at the middle of its step
    assert np.median(np.diff(series["t"])) <= 0.1 and 45.0 - 0.1 <= series["t"][-1] < 45.0

    monkeypatch.delenv(restart.ENV_OUT)
    monkeypatch.delenv(frames.ENV_DIR)
    fine = cylinder_re100_2d.configure("fixed", 8, **BOX)
    monkeypatch.setenv(restart.ENV_INIT, str(state))
    warm = cylinder_re100_2d.simulate(fine, t_fixed=4.0, t_free=0.0, chunk=50, snapshot=False, name="d8")
    monkeypatch.delenv(restart.ENV_INIT)
    cold = cylinder_re100_2d.simulate(fine, t_fixed=4.0, t_free=0.0, chunk=50, snapshot=False, name="d8")
    assert warm["t_start"] == pytest.approx(45.0) and "t_start" not in cold
    cl_warm, cl_cold = 2.0 * warm["history"][:, 6], 2.0 * cold["history"][:, 6]
    # the warm start oscillates from its first period; the cold one is still in its start-up (0.18 against 0.028
    # when written)
    assert warm["finite"] and np.ptp(cl_warm) > 0.1 and np.ptp(cl_warm) > 4 * np.ptp(cl_cold[len(cl_cold) // 2:])
