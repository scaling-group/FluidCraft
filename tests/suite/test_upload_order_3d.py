"""Host-to-device uploads are ordered with their first consumer.

``tests.checks.upload_order_3d`` repeats "upload, then at once the first consumer" with two data sets in turn and compares
every result bit for bit with the reference of its data set (computed with the upload read back and a pause
before the consumer). Before the uploads went through the solvers' own streams, a solve launched right after
the upload of the coarsest inverse could start on the previous inverse. The tests need the extensions and a
GPU (skipped otherwise); the same cases were run with 200 draws on the code before
and after the change.
"""

from __future__ import annotations

import pytest

from tests.checks import upload_order_3d
from fluidcraft.cuda import poisson3d as p3
from fluidcraft.cuda import step3d as c3

DRAWS = 40


def _check(cases):
    assert cases
    for c in cases:
        assert "error" not in c, c
        assert c["references_repeat"], c["case"]
        assert c["references_differ"], c["case"]        # otherwise a stale upload could not be seen
        assert c["differing"] == 0, (c["case"], c["differing"], c["draws"], c["largest_relative_difference"])


@pytest.mark.skipif(not p3.available(), reason=f"_fluidcraft_poisson3d: {p3.unavailable_reason()}")
def test_p3d_uploads_then_solve():
    _check(upload_order_3d.p3d_cases(DRAWS, quick=True))


@pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")
def test_core3d_uploads_then_step():
    _check(upload_order_3d.core3d_cases(DRAWS, quick=True))
