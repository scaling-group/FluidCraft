"""The multi-GPU scripts (the Poisson check and the 3D benchmark) import and parse their arguments without a GPU."""

import pytest

from tests.benchmarks import multigpu_3d
from tests.checks import multigpu_poisson3d


@pytest.mark.parametrize("module", [multigpu_poisson3d, multigpu_3d], ids=["multigpu_poisson3d", "multigpu_3d"])
def test_help_exits_cleanly(module):
    with pytest.raises(SystemExit) as e:
        module.main(["--help"])
    assert e.value.code == 0
