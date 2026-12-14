"""Lagrangian-marker immersed boundary (reference layer).

* :mod:`.ib`: the marker transfer, the immersed step and its strong coupling with a structure;
* :mod:`.block_fgmres`: one block-preconditioned FGMRES on (pressure, marker force) per stage;
* :mod:`.lattice_green`: a tabulated lattice response that approximates the marker operator.
"""
