"""B13 Taylor-Couette on small grids: the immersed step runs, converges and gets the torque sign."""

import pytest

from fluidcraft.cases.flows import taylor_couette_2d


def test_taylor_couette_converges_on_refinement():
    coarse, fine = taylor_couette_2d.run_grid(32), taylor_couette_2d.run_grid(64)
    assert fine["l2_u"] < coarse["l2_u"]
    assert coarse["torque"] < 0.0 and fine["torque"] < 0.0
    assert fine["torque_error"] < 0.2


@pytest.mark.parametrize("band", ["hf", "hf_c1"])
def test_history_free_band_puts_the_walls_in_place(band):
    """BDIM's walls sit about 0.3 h inside the bodies at sigma = 0.2; the rebuilt band's do not."""
    coarse = taylor_couette_2d.run_grid(32, band=band, corrector="once")
    fine = taylor_couette_2d.run_grid(64, band=band, corrector="once")
    assert coarse["l2_u"] / fine["l2_u"] > 2.5          # c0: 4.4e-3 -> 1.6e-3 on H200
    assert fine["torque_error"] < 0.02                   # c0: 0.8 % on H200 (BDIM: 7 %)
    assert abs(fine["wall_in_cells"]) < 0.1 and abs(fine["wall_out_cells"]) < 0.1
