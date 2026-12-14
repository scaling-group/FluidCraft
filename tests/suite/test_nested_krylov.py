"""The NK comparison of composite Krylov solvers and the B2NR bench: small smoke runs of the bench code."""

import numpy as np
import pytest

from tests.checks import nested_krylov
from fluidcraft.ref import nested


@pytest.mark.parametrize("ndim,n", [(2, 32), (3, 16)])
def test_every_solver_converges_and_repeats_bitwise(ndim, n):
    nst = nested_krylov._box(n, ndim, 2, align=8)
    mu = nested.poisson_weights(nst)
    rhs = nested_krylov.right_hand_side(nst, mu, seed=1)
    for method in nested_krylov.METHODS:
        out = nested_krylov.solve_case(f"{ndim}d-n{n}", nst, mu, rhs, method)
        for row in out["solves"]:
            assert row["true_relative_residual"] <= 10.0 * row["tol"], (method, row)
            assert row["iterations"] < 40, (method, row)
            assert row["repeats_bitwise_identical"], (method, row)


