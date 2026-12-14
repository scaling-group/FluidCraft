"""B5 on a coarse grid: the eel starts to swim head first, stably, and the field keeps zero momentum."""

import numpy as np

from fluidcraft.cases.bodies import eel_uniform_2d


def test_eel_profile_and_kinematics():
    s = np.linspace(0.0, 1.0, 2001)
    w = eel_uniform_2d.eel_width(s)
    assert w[0] == 0.0 and w[-1] == 0.0
    assert abs(w.max() - eel_uniform_2d.W_H) < 1e-12
    assert abs(eel_uniform_2d.eel_width(np.array([eel_uniform_2d.S_T]))[0] - eel_uniform_2d.W_T) < 1e-15
    sw = eel_uniform_2d.eel(0.02)
    gaps = np.hypot(np.diff(sw.s), np.diff(sw.width))
    assert gaps.max() < 0.011 and sw.head_tip and sw.tail_tip
    # straight at rest, the full amplitude after the ramp
    assert float(np.max(np.abs(np.asarray(eel_uniform_2d.eel_lateral(sw.s, 0.0))))) == 0.0
    tail = float(eel_uniform_2d.eel_lateral(np.array([1.0]), 1.25)[0])
    assert abs(abs(tail) - eel_uniform_2d.AMPLITUDE) < 1e-12


def test_eel_swims_head_first_on_a_coarse_grid():
    for sigma in (True, False):
        out = eel_uniform_2d.summary(eel_uniform_2d.simulate(0.02, sigma=sigma, t_end=1.0, box=(5.12, 2.56)))
        row = out["row"]
        assert row["finite"] and row["umax_max"] < 5.0
        assert row["momentum_abs_max"] < 1e-11
        assert row["extent_max"] < row["reach"]
        assert row["cg_iterations_max"] < 100
        assert out["period_means"][0] > 0.0, out["period_means"]
