"""A circular cylinder (2D): a disc of diameter ``diameter`` centred at ``centre``.

The exact signed distance ``|x - c| - D / 2``; the normal is the radial unit vector (``(dx, dy) / 1`` at the centre
itself, where the distance has no gradient). The arithmetic is that of the cylinders of the bench cases
(``fluidcraft.cases.flows.schaefer_turek_2d``, ``b3``), so that this program reproduces them bit for bit on their grids.
"""

import math

from fluidcraft.geometry import Param, namespace

DIM = 2
PARAMS = {
    "diameter": Param(1.0, "float", min=0.0, doc="diameter of the disc"),
    "centre": Param((0.0, 0.0), "point", doc="centre of the disc"),
}
DIFFERENTIABLE = ["diameter", "centre"]
LENGTH = "diameter"


def sdf(points, p):
    xp = namespace(points)
    c = p["centre"]
    dx, dy = points[0] - c[0], points[1] - c[1]
    r = xp.hypot(dx, dy)
    rs = xp.where(r > 0.0, r, 1.0)
    return r - 0.5 * p["diameter"], (dx / rs, dy / rs)


def velocity(points, t, p):
    xp = namespace(points)
    return (xp.zeros_like(points[0]), xp.zeros_like(points[0]))


def BOX(p):
    r, c = 0.5 * p["diameter"], p["centre"]
    return (c[0] - r, c[1] - r), (c[0] + r, c[1] + r)


def VOLUME(p):
    return math.pi * 0.25 * p["diameter"] ** 2
