"""A sphere (3D) of diameter ``diameter`` centred at ``centre``.

The exact signed distance ``|x - c| - D / 2`` with the radial unit normal (``(dx, dy, dz) / 1`` at the centre). The
arithmetic is that of the sphere of ``fluidcraft.cases.flows.sphere_3d``, so that this program reproduces it bit for bit.
"""

import math

from fluidcraft.geometry import Param, namespace

DIM = 3
PARAMS = {
    "diameter": Param(1.0, "float", min=0.0, doc="diameter of the sphere"),
    "centre": Param((0.0, 0.0, 0.0), "point", doc="centre of the sphere"),
}
DIFFERENTIABLE = ["diameter", "centre"]
LENGTH = "diameter"


def sdf(points, p):
    xp = namespace(points)
    dx, dy, dz = (x - q for x, q in zip(points, p["centre"]))
    r = xp.sqrt(dx * dx + dy * dy + dz * dz)
    rs = xp.where(r > 0.0, r, 1.0)
    return r - 0.5 * p["diameter"], (dx / rs, dy / rs, dz / rs)


def velocity(points, t, p):
    xp = namespace(points)
    return tuple(xp.zeros_like(points[0]) for _ in range(3))


def BOX(p):
    r, c = 0.5 * p["diameter"], p["centre"]
    return tuple(x - r for x in c), tuple(x + r for x in c)


def VOLUME(p):
    return math.pi * p["diameter"] ** 3 / 6.0
