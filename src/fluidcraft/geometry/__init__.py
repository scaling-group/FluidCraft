"""Geometry is code: a body is a small program ``sdf(points, p)``, ``velocity(points, t, p)`` with declared parameters.

* :mod:`fluidcraft.geometry.program`: the protocol, the loader and the reader of a case spec's ``[geometry]`` table;
* :mod:`fluidcraft.geometry.shapes`: the shapes library (cylinder2d, sphere3d, naca4_2d, egg_pillars3d);
* :mod:`fluidcraft.geometry.gates`: the geometry gates (Eikonal residual, normal, thickness, clearance, closedness and
  sign, volume, trace);
* :mod:`fluidcraft.geometry.case_geometry`: where each wired case puts its body, its default grids and its original shape
  function, for the gates and for the bit-for-bit proofs (``default.bitwise``);
* :mod:`fluidcraft.geometry.swimmers2d`: the midlines and outlines of the classic 2D swimmers (eel, fish);
* :mod:`fluidcraft.geometry.voxels3d`: the exact signed distance of a 3D geometry given as cells, at the grid's nodes;
* :mod:`fluidcraft.geometry.cli`: ``fluidcraft geometry show|check``.

This module imports nothing heavy: geometry programs import :class:`Param` and :func:`namespace` from here.
"""

from .program import Param, Program, bind_block, describe, from_block, library, load, namespace, resting

__all__ = ["Param", "Program", "bind_block", "describe", "from_block", "library", "load", "namespace", "resting"]
