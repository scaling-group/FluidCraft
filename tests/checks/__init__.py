"""Checks of the solver: the CUDA layer against the reference layer step by step, and properties of the discretisation
(time order, precision, conservation, multi-GPU slabs). A folder of the repository, not of the installed package: run
from the repository's root folder, ``python -m tests.checks.<module> <case>`` or ``fluidcraft score <module>.<case>``."""

FLUIDCRAFT_CASES = True             # fluidcraft.case_registry lists the CASES of this package's modules
