"""The CUDA whole step (``cuda/step2d``, :mod:`fluidcraft.cuda`) on B10 against the reference layer.

Each path is marched twice on the coarsest K1 grid: it must match the reference within the K1
tolerances, and the two marches must be bitwise equal (velocity, potential, forces, CG
iterations). The repeat check guards against races in the fused multigrid kernels: a review
found one in ``mg_fine`` that made the V-cycle unrepeatable.

Skipped unless the extension ``_fluidcraft_step2d`` is built and a GPU is present.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluidcraft.cuda import step2d as fast

pytestmark = pytest.mark.skipif(not fast.available(), reason=f"_fluidcraft_step2d: {fast.unavailable_reason()}")

STEPS = 20
# the baseline, its float64 twin, and every path that runs the tile kernels (fused, hybrid, cluster)
PATHS = ("base_graph_f32_tail", "base_graph_f64_tail", "fused_f32_tail_pdl", "hybrid_nu_f32_tail_pdl",
         "hybrid_nu_f64_tail_pdl", "cluster2_f32_pdl")


@pytest.fixture(scope="module")
def channel():
    from tests.checks import step2d_lockstep as k1

    setup = k1.channel_case(0)
    return k1, setup, k1.reference_channel(setup, STEPS)


@pytest.mark.parametrize("name", PATHS)
def test_step_matches_reference_and_repeats_bitwise(channel, name):
    k1, setup, ref = channel
    dtype, opts = k1.VARIANTS[name]
    first = k1.cuda_channel(setup, STEPS, mg_dtype=dtype, options=opts)
    second = k1.cuda_channel(setup, STEPS, mg_dtype=dtype, options=opts)
    cmp = k1.compare(ref, first)
    tol = k1.FP64_TOL if dtype == np.float64 else k1.FP32_TOL
    assert cmp["u_rel"] < tol, cmp
    assert cmp["force_rel"] < tol, cmp
    assert k1._same_state(first, second), f"{name}: two marches of the same variant differ"
