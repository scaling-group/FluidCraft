"""Names of the convection schemes of the device steps (the keys of ``fluidcraft.ref.ops.CONVECTION`` they have).

``central`` is ``ops.convection_central``. ``quick`` and ``quick_limited`` are
``ops.make_convection_upwind`` with ``ops._face_quick`` (Leonard's quadratic upwind interpolation,
``(6 c + 3 d - u) / 8``) and ``ops._face_quick_limited`` (the same kept between ``c`` and
``median(10 c - 9 u, c, d)``). The devices take them on periodic grids: the 3D step (``Flow3D``, ``Swim3D``) and
the moving-body ``MovingBody2D``. The fixed-body 2D step (``Flow2D``)
has the central scheme only and must be given its name.

The default of the fast layer is resolved here and nowhere else: a device step built without a
scheme takes the default of the reference layer (``ops.DEFAULT_CONVECTION``, ``"quick"``), read when
the step is built, so the override ``ops.default_convection`` reaches the devices too.
"""

from ..ref import ops

CONVECTION_SCHEMES = {"central": 0, "quick": 1, "quick_limited": 2}

# The schemes of the 3D step (``fluidcraft.cuda.step3d.Flow3D``): the above and ``weno3`` (QUICK with
# WENO-Z weights, ``ops.CONVECTION["weno3"]``; cuda/step3d flow.cuh ``face_weno3``). The 2D steps have not been
# checked with it, so they refuse the name.
STEP3D_SCHEMES = {**CONVECTION_SCHEMES, "weno3": 3}


def scheme_name(spec=None, table=None) -> str:
    """The device scheme of ``spec``: ``None`` is the current default, a name is checked against ``table``
    (default :data:`CONVECTION_SCHEMES`)."""
    table = CONVECTION_SCHEMES if table is None else table
    name = ops.convection_name(spec)
    if name not in table:
        raise ValueError(f"convection must be one of {tuple(table)}, got {name!r}")
    return name


def scheme_code(spec=None, table=None) -> int:
    table = CONVECTION_SCHEMES if table is None else table
    return table[scheme_name(spec, table)]
