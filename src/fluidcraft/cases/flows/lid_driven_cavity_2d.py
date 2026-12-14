"""The 2D lid-driven square cavity, Re = 100 to 10000.

A unit square, no slip on all four walls, the lid y = 1 moving in +x at
U = 1, the other three walls at rest; Re = U L / nu. The four walls are the
sides of a bounded MAC grid of N x N cells (:mod:`fluidcraft.ref.boundary`,
the set-up of :mod:`fluidcraft.cases.heat.cavity_natural_convection_2d` with ``walls="domain"`` and no
buoyancy); the lid is ``Side("wall", lid)``, whose tangential ghost value
``2 V - u_inner`` meets V = 1 on the wall to second order. The step is the
Heun step of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` (no
body), the time step ``min(0.5 h^2 / (4 nu), cfl h / U)``.

Sources (journal page numbers; the numbers in the tables below are copied as
printed, the mirroring of Botella & Peyret is done in code by
:func:`botella_in_our_frame`):

* Ghia: U. Ghia, K. N. Ghia, C. T. Shin, J. Comput. Phys. 48, 387-411 (1982),
  doi 10.1016/0021-9991(82)90058-4. Stream function-vorticity, multigrid,
  uniform 129^2 (Re 100, 400, 1000, 3200) and 257^2 (Re 5000, 7500, 10000).
  Table I (p. 398) u on x = 1/2, Table II (p. 399) v on y = 1/2, both at
  points of the 129 grid; Table IV (p. 406) vorticity on the lid; Table V
  (pp. 408-409) the primary vortex.
* Botella: O. Botella, R. Peyret, Comput. Fluids 27, 421-433 (1998), doi
  10.1016/S0045-7930(98)00002-4. Chebyshev collocation with the corner
  singularity subtracted, N = 160, Re 100 and 1000. The lid moves in -x
  (p. 422): their flow is ours mirrored, x -> 1 - x, u -> -u, v -> v, psi ->
  -psi; their vorticity dv/dx - du/dy (p. 423) of the mirrored flow equals
  du/dy - dv/dx of ours, Ghia's sign. Tables 2, 3, 5 (Re 100), 6, 9, 10, 11,
  19 (Re 1000).
* Erturk: E. Erturk, T. C. Corke, C. Gokcol, Int. J. Numer. Meth. Fluids 48,
  747-774 (2005), doi 10.1002/fld.953. Stream function-vorticity, second-order
  central differences, 601^2 (all values below), Re 1000 to 21000; Tables
  II-III (pp. 756-757: 601^2 and Richardson-extrapolated primary psi, omega),
  V (p. 764: vortex centres), VI and VII (pp. 768-769: centreline velocities).
  Their vorticity has the opposite sign of Ghia's (omega = -lap psi).

Conventions of the report: psi with u = dpsi/dy, psi = 0 on the walls, so the
primary vortex has psi < 0 (Ghia's and Erturk's sign); vorticity in Ghia's sign
omega = du/dy - dv/dx (positive at the primary centre and on the lid). Every
source value is converted to these conventions before it is compared.

Quantities: u on the vertical centreline and v on the horizontal centreline
(the face column x = 1/2 and the face row y = 1/2 of an even grid, with the
wall values, cubic Lagrange interpolation along the line to each source's
points; Ghia's points are the 129-grid points (k - 1) / 128, the others as
printed); their extrema (cubic interpolant resampled at 1e-4 around the
largest sample, as Botella p. 423); the primary vortex (minimum of psi on the
grid nodes refined by a least-squares quadratic on the 3 x 3 nodes around it,
psi and omega of that fit at the centre); the vorticity on the lid (du/dy at
the wall from the wall value and the two cells below it, second order) at
Ghia's points; psi on the grid nodes by integrating u from the bottom wall
(psi on the lid is the net flux through a vertical line, a check).

Steadiness: the largest change of a velocity value between the ends of two
chunks, per unit time, below ``steady`` three chunks in a row (after
``t_min``). Re >= 7500: the flow is reported unsteady from about Re 7400-8000
(Erturk p. 755 citing three studies), while Ghia's and Erturk's values there
are steady solutions; these runs march to an end time and compare the field
averaged over the last ``avg`` time units, report only (``report_only``).

Two routes: ``python -m fluidcraft.cases.flows.lid_driven_cavity_2d`` with spec strings (unchanged), and
``fluidcraft score lid_driven_cavity_2d.run`` / ``--spec case.toml`` through ``KNOBS["run"]``
(:func:`run`: one run from rest per grid).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import heat_runs

LID = 1.0                   # lid speed
COURANT = 0.25              # dt <= COURANT h / LID
DIFFUSION_SAFETY = 0.5      # dt <= safety h^2 / (4 nu)
EPS_CELLS = 1.0
TOL = 1e-9                  # relative residual of the Poisson solves
STEADY = 1e-6               # largest velocity change per unit time, three chunks in a row
CHUNK_TIME = 1.0
UNSTEADY_FROM = 7500.0      # Re at and above which the run is report-only (time-averaged)
# end time per Re (a cap for steady runs, the end of an averaging run); estimates, not from the sources
T_MAX = {100: 80.0, 400: 150.0, 1000: 300.0, 3200: 800.0, 5000: 1200.0, 7500: 1500.0, 10000: 1500.0}
AVERAGE = 300.0             # averaging window of a report-only run, time units
QUICK = {"n": 32, "t": 1.0}

# ----------------------------------------------------------------------------- the sources

# Ghia Table I (p. 398): u on x = 1/2 at the 129-grid points k (y = (k - 1) / 128), and Table II (p. 399): v on
# y = 1/2 at the points k (x = (k - 1) / 128). Columns Re 100, 400, 1000, 3200, 5000, 7500, 10000.
GHIA_RE = (100, 400, 1000, 3200, 5000, 7500, 10000)
GHIA_U_POINTS = (129, 126, 125, 124, 123, 110, 95, 80, 65, 59, 37, 23, 14, 10, 9, 8, 1)
GHIA_U = {
    100: (1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090, -0.15662,
          -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.0),
    400: (1.0, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477, -0.17119, -0.32726,
          -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.0),
    1000: (1.0, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080, -0.10648, -0.27805,
           -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.0),
    3200: (1.0, 0.53236, 0.48296, 0.46547, 0.46101, 0.34682, 0.19791, 0.07156, -0.04272, -0.86636, -0.24427,
           -0.34323, -0.41933, -0.37827, -0.35344, -0.32407, 0.0),
    5000: (1.0, 0.48223, 0.46120, 0.45992, 0.46036, 0.33556, 0.20087, 0.08183, -0.03039, -0.07404, -0.22855,
           -0.33050, -0.40435, -0.43643, -0.42901, -0.41165, 0.0),
    7500: (1.0, 0.47244, 0.47048, 0.47323, 0.47167, 0.34228, 0.20591, 0.08342, -0.03800, -0.07503, -0.23176,
           -0.32393, -0.38324, -0.43025, -0.43590, -0.43154, 0.0),
    10000: (1.0, 0.47221, 0.47783, 0.48070, 0.47804, 0.34635, 0.20673, 0.08344, 0.03111, -0.07540, -0.23186,
            -0.32709, -0.38000, -0.41657, -0.42537, -0.42735, 0.0),
}
GHIA_V_POINTS = (129, 125, 124, 123, 122, 117, 111, 104, 65, 31, 30, 21, 13, 11, 10, 9, 1)
GHIA_V = {
    100: (0.0, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454, 0.17527, 0.17507,
          0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.0),
    400: (0.0, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598, 0.05186, 0.30174, 0.30203,
          0.28124, 0.22965, 0.20920, 0.19713, 0.18360, 0.0),
    1000: (0.0, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966, 0.02526, 0.32235, 0.33075,
           0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.0),
    3200: (0.0, -0.39017, -0.47425, -0.52357, -0.54053, -0.44307, -0.37401, -0.31184, 0.00999, 0.28188, 0.29030,
           0.37119, 0.42768, 0.41906, 0.40917, 0.39560, 0.0),
    5000: (0.0, -0.49774, -0.55069, -0.55408, -0.52876, -0.41442, -0.36214, -0.30018, 0.00945, 0.27280, 0.28066,
           0.35368, 0.42951, 0.43648, 0.43329, 0.42447, 0.0),
    7500: (0.0, -0.53858, -0.55216, -0.52347, -0.48590, -0.41050, -0.36213, -0.30448, 0.00824, 0.27348, 0.28117,
           0.35060, 0.41824, 0.43564, 0.44030, 0.43979, 0.0),
    10000: (0.0, -0.54302, -0.52987, -0.49099, -0.45863, -0.41496, -0.36737, -0.30719, 0.00831, 0.27224, 0.28003,
            0.35070, 0.41487, 0.43124, 0.43733, 0.43983, 0.0),
}
# out of trend as printed (neighbours and the other Re disagree): reported, not scored. (Re, point k)
GHIA_SUSPECT_U = {(3200, 59): "printed -0.86636 between -0.04272 and -0.24427",
                  (10000, 65): "printed +0.03111, every other Re negative there"}
GHIA_SUSPECT_V = {(400, 117): "printed -0.23827 between -0.22847 and the minimum -0.44993"}
# Ghia Table IV (p. 406): vorticity on the lid at x = 0.0625 k, k = 1..15 (Ghia's sign).
GHIA_LID_X = tuple(0.0625 * k for k in range(1, 16))
GHIA_LID = {
    100: (40.0110, 22.5378, 16.2862, 12.7844, 10.4199, 8.69628, 7.43218, 6.57451, 6.13973, 6.18946, 6.82674,
          8.22110, 10.7414, 15.6591, 30.7923),
    400: (53.6863, 34.6351, 26.5825, 21.0985, 16.8900, 13.7040, 11.4537, 10.0545, 9.38889, 9.34599, 9.88979,
          11.2018, 13.9068, 19.6859, 35.0773),
    1000: (75.5980, 51.0557, 40.5437, 32.2953, 25.4341, 20.2666, 16.8350, 14.8901, 14.0928, 14.1374, 14.8061,
           16.0458, 18.3120, 23.8707, 42.1124),
    3200: (126.670, 89.3391, 75.6401, 61.7864, 47.1443, 35.8795, 28.9413, 25.3889, 24.1457, 24.4639, 25.8572,
           27.9514, 30.4779, 34.2327, 49.9664),
    5000: (146.702, 103.436, 91.5682, 77.9509, 60.0065, 45.8622, 37.3609, 33.0115, 31.3793, 31.5791, 33.0486,
           35.3504, 38.0436, 41.3394, 56.7091),
    7500: (180.927, 125.131, 111.115, 98.2364, 75.6334, 56.9345, 45.9128, 40.3982, 38.3834, 38.6951, 40.6123,
           43.5641, 46.8901, 50.0769, 61.4046),
    10000: (209.452, 145.073, 127.928, 116.275, 90.0231, 67.1400, 53.5905, 46.8271, 44.3287, 44.6303, 46.8672,
            50.3792, 54.3725, 57.7756, 66.0352),
}
# Ghia Table V (pp. 408-409): primary vortex psi, omega (Ghia's sign), centre (x, y).
GHIA_PRIMARY = {
    100: (-0.103423, 3.16646, (0.6172, 0.7344)), 400: (-0.113909, 2.29469, (0.5547, 0.6055)),
    1000: (-0.117929, 2.04968, (0.5313, 0.5625)), 3200: (-0.120377, 1.98860, (0.5165, 0.5469)),
    5000: (-0.118966, 1.86016, (0.5117, 0.5352)), 7500: (-0.119976, 1.87987, (0.5117, 0.5322)),
    10000: (-0.119731, 1.88082, (0.5117, 0.5333)),
}

# Botella, as printed, in their frame (lid in -x). Re 1000, Table 9 (p. 426): u on x = 1/2; Table 10 (p. 427):
# v on y = 1/2; Table 19 (p. 431): vorticity on the lid; Table 6 (p. 425): primary vortex; Table 11 (p. 428):
# centreline extrema. Re 100: Table 2 (p. 424) extrema, Table 3 omega(1/2, 1/2), Table 5 omega(1/2, 1).
BOTELLA_RAW = {
    1000: {
        "u_vertical": ((1.0, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5, 0.4531, 0.2813, 0.1719,
                        0.1016, 0.0703, 0.0625, 0.0547, 0.0),
                       (-1.0, -0.6644227, -0.5808359, -0.5169277, -0.4723329, -0.3372212, -0.1886747, -0.0570178,
                        0.0620561, 0.1081999, 0.2803696, 0.3885691, 0.3004561, 0.2228955, 0.2023300, 0.1812881,
                        0.0)),
        "v_horizontal": ((0.0, 0.0312, 0.0391, 0.0469, 0.0547, 0.0937, 0.1406, 0.1953, 0.5, 0.7656, 0.7734, 0.8437,
                          0.9062, 0.9219, 0.9297, 0.9375, 1.0),
                         (0.0, -0.2279225, -0.2936869, -0.3553213, -0.4103754, -0.5264392, -0.4264545, -0.3202137,
                          0.0257995, 0.3253592, 0.3339924, 0.3769189, 0.3330442, 0.3099097, 0.2962703, 0.2807056,
                          0.0)),
        "lid": ((0.9375, 0.8750, 0.8125, 0.7500, 0.6875, 0.6250, 0.5625, 0.5000, 0.4375, 0.3750, 0.3125, 0.2500,
                 0.1875, 0.1250, 0.0625),
                (72.63795, 50.50730, 40.21384, 32.01224, 25.19252, 20.06667, 16.66992, 14.75342, 13.98148,
                 14.05334, 14.75229, 16.02919, 18.35666, 24.05671, 42.70770)),
        "primary": (0.1189366, 2.067753, (0.4692, 0.5652)),
        "u_max": (0.3885698, 0.1717), "v_max": (0.3769447, 0.8422), "v_min": (-0.5270771, 0.0908),
    },
    100: {
        "u_max": (0.2140424, 0.4581), "v_max": (0.1795728, 0.7630), "v_min": (-0.2538030, 0.1896),
        "omega_centre": 1.174412, "lid_mid": 6.564094,
    },
}

# Erturk Table VI (p. 768): u on x = 1/2; Table VII (p. 769): v on y = 1/2 (601^2). Columns Re 1000, 2500, 5000,
# 7500, 10000.
ERTURK_U_Y = (1.0, 0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.50, 0.20, 0.18, 0.16, 0.14, 0.12,
              0.10, 0.08, 0.06, 0.04, 0.02, 0.0)
ERTURK_U = {
    1000: (1.0, 0.8486, 0.7065, 0.5917, 0.5102, 0.4582, 0.4276, 0.4101, 0.3993, 0.3913, 0.3838, -0.0620, -0.3756,
           -0.3869, -0.3854, -0.3690, -0.3381, -0.2960, -0.2472, -0.1951, -0.1392, -0.0757, 0.0),
    2500: (1.0, 0.7704, 0.5924, 0.4971, 0.4607, 0.4506, 0.4470, 0.4424, 0.4353, 0.4256, 0.4141, -0.0403, -0.3228,
           -0.3439, -0.3688, -0.3965, -0.4200, -0.4250, -0.3979, -0.3372, -0.2547, -0.1517, 0.0),
    5000: (1.0, 0.6866, 0.5159, 0.4749, 0.4739, 0.4738, 0.4683, 0.4582, 0.4452, 0.4307, 0.4155, -0.0319, -0.3100,
           -0.3285, -0.3467, -0.3652, -0.3876, -0.4168, -0.4419, -0.4272, -0.3480, -0.2223, 0.0),
    7500: (1.0, 0.6300, 0.4907, 0.4817, 0.4860, 0.4824, 0.4723, 0.4585, 0.4431, 0.4275, 0.4123, -0.0287, -0.3038,
           -0.3222, -0.3406, -0.3587, -0.3766, -0.3978, -0.4284, -0.4491, -0.3980, -0.2633, 0.0),
    10000: (1.0, 0.5891, 0.4837, 0.4891, 0.4917, 0.4843, 0.4711, 0.4556, 0.4398, 0.4243, 0.4095, -0.0268, -0.2998,
            -0.3179, -0.3361, -0.3543, -0.3721, -0.3899, -0.4142, -0.4469, -0.4259, -0.2907, 0.0),
}
ERTURK_V_X = (1.0, 0.985, 0.970, 0.955, 0.940, 0.925, 0.910, 0.895, 0.880, 0.865, 0.850, 0.500, 0.150, 0.135,
              0.120, 0.105, 0.090, 0.075, 0.060, 0.045, 0.030, 0.015, 0.0)
ERTURK_V = {
    1000: (0.0, -0.0973, -0.2173, -0.3400, -0.4417, -0.5052, -0.5263, -0.5132, -0.4803, -0.4407, -0.4028, 0.0258,
           0.3756, 0.3705, 0.3605, 0.3460, 0.3273, 0.3041, 0.2746, 0.2349, 0.1792, 0.1019, 0.0),
    2500: (0.0, -0.1675, -0.3725, -0.5192, -0.5603, -0.5268, -0.4741, -0.4321, -0.4042, -0.3843, -0.3671, 0.0160,
           0.3918, 0.4078, 0.4187, 0.4217, 0.4142, 0.3950, 0.3649, 0.3238, 0.2633, 0.1607, 0.0),
    5000: (0.0, -0.2441, -0.5019, -0.5700, -0.5139, -0.4595, -0.4318, -0.4147, -0.3982, -0.3806, -0.3624, 0.0117,
           0.3699, 0.3878, 0.4070, 0.4260, 0.4403, 0.4426, 0.4258, 0.3868, 0.3263, 0.2160, 0.0),
    7500: (0.0, -0.2991, -0.5550, -0.5434, -0.4748, -0.4443, -0.4283, -0.4118, -0.3938, -0.3755, -0.3574, 0.0099,
           0.3616, 0.3779, 0.3950, 0.4137, 0.4337, 0.4495, 0.4494, 0.4210, 0.3608, 0.2509, 0.0),
    10000: (0.0, -0.3419, -0.5712, -0.5124, -0.4592, -0.4411, -0.4256, -0.4078, -0.3895, -0.3715, -0.3538, 0.0088,
            0.3562, 0.3722, 0.3885, 0.4056, 0.4247, 0.4449, 0.4566, 0.4409, 0.3844, 0.2756, 0.0),
}
# Erturk primary vortex, their sign (psi < 0, omega < 0): 601^2 (Table V), Richardson-extrapolated (Tables II-III),
# centre (Table V).
ERTURK_PRIMARY = {
    1000: (-0.118781, -2.065530, -0.118942, -2.067213, (0.5300, 0.5650)),
    2500: (-0.121035, -1.969675, -0.121470, -1.976117, (0.5200, 0.5433)),
    5000: (-0.121289, -1.926601, -0.122233, -1.940732, (0.5150, 0.5350)),
    7500: (-0.120924, -1.904883, -0.122386, -1.926969, (0.5133, 0.5317)),
    10000: (-0.120403, -1.888987, -0.122390, -1.919018, (0.5117, 0.5300)),
}


def ghia_y(points) -> np.ndarray:
    """Positions of Ghia's 129-grid points k: (k - 1) / 128."""
    return (np.asarray(points, dtype=np.float64) - 1.0) / 128.0


def botella_in_our_frame(re: int) -> dict:
    """Botella's values mirrored onto our cavity (lid in +x): x -> 1 - x, u -> -u, v -> v, psi -> -psi.

    Their vorticity is dv/dx - du/dy of their flow, which is du/dy - dv/dx of ours (Ghia's sign): unchanged.
    """
    raw = BOTELLA_RAW.get(int(re))
    if raw is None:
        return {}
    out = {}
    if "u_vertical" in raw:
        y, u = raw["u_vertical"]
        out["u_vertical"] = (np.asarray(y), -np.asarray(u))
    if "v_horizontal" in raw:
        x, v = raw["v_horizontal"]
        out["v_horizontal"] = (1.0 - np.asarray(x), np.asarray(v))
    if "lid" in raw:
        x, w = raw["lid"]
        out["lid"] = (1.0 - np.asarray(x), np.asarray(w))
    if "primary" in raw:
        psi, omega, (x, y) = raw["primary"]
        out["primary"] = (-psi, omega, (1.0 - x, y))
    # their u maximum on x = 1/2 is our minimum; v keeps its sign, its position mirrors
    out["u_min"] = (-raw["u_max"][0], raw["u_max"][1])
    out["v_max"] = (raw["v_max"][0], 1.0 - raw["v_max"][1])
    out["v_min"] = (raw["v_min"][0], 1.0 - raw["v_min"][1])
    if "omega_centre" in raw:
        out["omega_centre"] = raw["omega_centre"]          # at (1/2, 1/2), a fixed point of the mirror
    if "lid_mid" in raw:
        out["lid_mid"] = raw["lid_mid"]                    # at (1/2, 1)
    return out


# ----------------------------------------------------------------------------- set-up


def configure(re: float, n: int, cfl: float = COURANT, tol: float = TOL, conv: str | None = None) -> dict:
    n = int(n)
    if n % 2 or n < 8:
        raise ValueError(f"need an even N >= 8 (the centrelines are face lines), got {n}")
    h = 1.0 / n
    nu = LID / float(re)
    dt = min(DIFFUSION_SAFETY * h * h / (4.0 * nu), cfl * h / LID)
    grid = Grid.bounded((n, n), h, align=16)
    return {"re": float(re), "n": n, "grid": grid, "h": h, "nu": nu, "dt": dt, "cfl": cfl, "tol": tol,
            "courant": LID * dt / h, "sigma": nu * dt / h**2, "convection": convection_option.name(conv)}


def lid_velocity(points):
    """The lid: (U, 0) at the positions of each component on y = 1."""
    x = np.asarray(points[0], dtype=np.float64)
    return (np.full_like(x, LID), np.zeros_like(x))


def boundary_conditions():
    return ((Side("wall"), Side("wall")), (Side("wall"), Side("wall", lid_velocity)))


def _far(points):
    x = np.asarray(points[0], dtype=np.float64)
    return np.full_like(x, 1e3), (np.ones_like(x), np.zeros_like(x))


def _at_rest(points):
    return (np.zeros_like(points[0]), np.zeros_like(points[0]))


_BUILT: dict = {}


def build(cfg: dict) -> dict:
    """Step, fill and compiled runners of a configuration; kept per (Re, N, cfl, tol, scheme) within a process."""
    key = (cfg["re"], cfg["n"], cfg["cfl"], cfg["tol"], cfg["convection"])
    if key not in _BUILT:
        _BUILT[key] = _build(cfg)
    return _BUILT[key]


def _build(cfg: dict) -> dict:
    grid, dt = cfg["grid"], cfg["dt"]
    bc = boundary_conditions()
    imm = measure(grid, _far, _at_rest, EPS_CELLS)          # no body: the domain walls only
    step = make_bounded_immersed_step(grid, cfg["nu"], dt, bc, tol=cfg["tol"],
                                      **convection_option.options(cfg["convection"], grid))
    fill = make_fill(grid, bc)
    inner = [jnp.asarray(grid.face_mask(d)) for d in range(2)]

    def segment(u, phi, acc, t0, avg_from, steps):
        """``steps`` steps from the time ``t0``; the velocity after every step that ends at or after ``avg_from``
        is added to ``acc``. Returns the state, ``acc``, the count added and the CG iterations (max, sum)."""
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, grid.h, "mg", grid.periodic)

        def body(carry, k):
            u, phi, acc, added, it_max, it_sum = carry
            u, phi, st = step(u, phi, imm, precond)
            it = st["iterations"].astype(jnp.int32)
            take = t0 + (k + 1) * dt >= avg_from - 1e-9 * dt
            acc = tuple(a + jnp.where(take, b, 0.0) for a, b in zip(acc, u))
            return (u, phi, acc, added + take.astype(jnp.int32), jnp.maximum(it_max, it.max()),
                    it_sum + it.sum().astype(jnp.int32)), None

        zero = jnp.zeros((), dtype=jnp.int32)
        out, _ = jax.lax.scan(body, (u, phi, acc, zero, zero, zero), jnp.arange(steps), length=steps)
        return out

    def change(u, v):
        return jnp.max(jnp.stack([jnp.max(jnp.where(m, jnp.abs(a - b), 0.0)) for a, b, m in zip(u, v, inner)]))

    return {"bc": bc, "imm": imm, "step": step, "fill": fill, "segment": segment, "change": jax.jit(change),
            "runners": {}, "start_u": fill((jnp.zeros(grid.shape), jnp.zeros(grid.shape)))}


# ----------------------------------------------------------------------------- measurements


def lagrange(xs, ys, xq, points: int = 4) -> np.ndarray:
    """Piecewise Lagrange interpolation through the ``points`` samples nearest each query (``xs`` increasing)."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    xq = np.atleast_1d(np.asarray(xq, dtype=np.float64))
    out = np.empty_like(xq)
    m = len(xs)
    for q, x in enumerate(xq):
        k = int(np.searchsorted(xs, x))
        lo = min(max(k - points // 2, 0), m - points)
        sx, sy = xs[lo:lo + points], ys[lo:lo + points]
        hit = np.nonzero(np.abs(sx - x) < 1e-13)[0]
        if hit.size:
            out[q] = sy[hit[0]]
            continue
        total = 0.0
        for a in range(points):
            w = 1.0
            for b in range(points):
                if b != a:
                    w *= (x - sx[b]) / (sx[a] - sx[b])
            total += w * sy[a]
        out[q] = total
    return out


def extremum(xs, ys, kind: str = "max", resolution: float = 1e-4) -> tuple[float, float]:
    """Largest (or smallest) value of the cubic interpolant, resampled at ``resolution`` around the extreme sample."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    sign = 1.0 if kind == "max" else -1.0
    k = int(np.argmax(sign * ys))
    a, b = xs[max(k - 1, 0)], xs[min(k + 1, len(xs) - 1)]
    fine = np.linspace(a, b, max(int(math.ceil((b - a) / resolution)), 2) + 1)
    vals = lagrange(xs, ys, fine)
    j = int(np.argmax(sign * vals))
    return float(vals[j]), float(fine[j])


def _quadratic_fit(px, py, f):
    """Least-squares ``f ~ c0 + c1 x + c2 y + c3 x^2 + c4 x y + c5 y^2`` on the given points."""
    a = np.stack([np.ones_like(px), px, py, px * px, px * py, py * py], axis=1)
    return np.linalg.lstsq(a, f, rcond=None)[0]


def _quadratic_eval(c, x, y):
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y


def fields_on_nodes(cfg: dict, u) -> dict:
    """psi and omega (Ghia's sign) on the (N + 1)^2 grid nodes, x_i = i h, y_j = j h; index [i, j]."""
    grid, h, n = cfg["grid"], cfg["h"], cfg["n"]
    g0, g1 = grid.ghost
    un, vn = np.asarray(u[0], dtype=np.float64), np.asarray(u[1], dtype=np.float64)
    cols = un[g0:g0 + n + 1, g1:g1 + n]                       # u on the x-faces x_i, cells j
    psi = np.concatenate([np.zeros((n + 1, 1)), np.cumsum(cols, axis=1) * h], axis=1)
    # omega = du/dy - dv/dx at the node (i, j); stored u[i, j] at (x_i, y_j + h/2), v[i, j] at (x_i + h/2, y_j)
    du = (un[g0:g0 + n + 1, g1:g1 + n + 1] - un[g0:g0 + n + 1, g1 - 1:g1 + n]) / h
    dv = (vn[g0:g0 + n + 1, g1:g1 + n + 1] - vn[g0 - 1:g0 + n, g1:g1 + n + 1]) / h
    return {"psi": psi, "omega": du - dv}


def centrelines(cfg: dict, u) -> dict:
    """u on x = 1/2 at the cell centres plus the walls; v on y = 1/2 likewise."""
    grid, h, n = cfg["grid"], cfg["h"], cfg["n"]
    g0, g1 = grid.ghost
    un, vn = np.asarray(u[0], dtype=np.float64), np.asarray(u[1], dtype=np.float64)
    centres = (np.arange(n) + 0.5) * h
    pos = np.concatenate([[0.0], centres, [1.0]])
    u_line = np.concatenate([[0.0], un[g0 + n // 2, g1:g1 + n], [LID]])
    v_line = np.concatenate([[0.0], vn[g0:g0 + n, g1 + n // 2], [0.0]])
    return {"y": pos, "u": u_line, "x": pos.copy(), "v": v_line}


def lid_vorticity(cfg: dict, u) -> tuple[np.ndarray, np.ndarray]:
    """du/dy on y = 1 at the nodes x_i = i h, i = 1..N-1: ``(8 U - 9 u_1 + u_2) / (3 h)`` (second order)."""
    grid, h, n = cfg["grid"], cfg["h"], cfg["n"]
    g0, g1 = grid.ghost
    un = np.asarray(u[0], dtype=np.float64)
    top, below = un[g0 + 1:g0 + n, g1 + n - 1], un[g0 + 1:g0 + n, g1 + n - 2]
    return np.arange(1, n) * h, (8.0 * LID - 9.0 * top + below) / (3.0 * h)


def primary_vortex(cfg: dict, nodes: dict) -> dict:
    """Minimum of psi over the interior nodes, refined by a quadratic on the 3 x 3 nodes around it."""
    h, n = cfg["h"], cfg["n"]
    psi, omega = nodes["psi"], nodes["omega"]
    inner = psi[1:n, 1:n]
    i, j = np.unravel_index(int(np.argmin(inner)), inner.shape)
    i, j = i + 1, j + 1
    i, j = min(max(i, 1), n - 1), min(max(j, 1), n - 1)
    di, dj = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2), indexing="ij")
    px, py = di.ravel().astype(np.float64), dj.ravel().astype(np.float64)
    cp = _quadratic_fit(px, py, psi[i + di, j + dj].ravel())
    # stationary point of the quadratic: grad = 0
    m = np.array([[2.0 * cp[3], cp[4]], [cp[4], 2.0 * cp[5]]])
    try:
        sx, sy = np.linalg.solve(m, -cp[1:3])
    except np.linalg.LinAlgError:
        sx, sy = 0.0, 0.0
    if abs(sx) > 1.0 or abs(sy) > 1.0:          # outside the stencil: keep the node
        sx, sy = 0.0, 0.0
    co = _quadratic_fit(px, py, omega[i + di, j + dj].ravel())
    return {"psi": float(_quadratic_eval(cp, sx, sy)), "omega": float(_quadratic_eval(co, sx, sy)),
            "centre": [float((i + sx) * h), float((j + sy) * h)], "node": [int(i), int(j)],
            "psi_node": float(psi[i, j]), "omega_node": float(omega[i, j])}


def max_divergence(cfg: dict, u) -> float:
    grid = cfg["grid"]
    div = np.asarray(ops.divergence(u, cfg["h"]))
    return float(np.max(np.abs(div[grid.cell_mask()])))


def measure_state(cfg: dict, u) -> dict:
    lines = centrelines(cfg, u)
    nodes = fields_on_nodes(cfg, u)
    lid_x, lid_w = lid_vorticity(cfg, u)
    n = cfg["n"]
    u_min = extremum(lines["y"], lines["u"], "min")
    v_max = extremum(lines["x"], lines["v"], "max")
    v_min = extremum(lines["x"], lines["v"], "min")
    return {"lines": lines, "nodes": nodes, "lid": (lid_x, lid_w), "primary": primary_vortex(cfg, nodes),
            "u_min": list(u_min), "v_max": list(v_max), "v_min": list(v_min),
            "omega_centre": float(nodes["omega"][n // 2, n // 2]),
            "lid_mid": float(lid_w[n // 2 - 1]),
            "psi_lid_max": float(np.max(np.abs(nodes["psi"][:, n]))),
            "max_divergence": max_divergence(cfg, u)}


# ----------------------------------------------------------------------------- comparison


def _profile(name: str, pos, ours, ref, skip=()) -> dict:
    """Pointwise comparison of a profile, the walls (trivial) and the ``skip`` indices left out of the norms."""
    pos, ours, ref = np.asarray(pos, float), np.asarray(ours, float), np.asarray(ref, float)
    err = ours - ref
    use = np.array([(0.0 < p < 1.0) and (k not in skip) for k, p in enumerate(pos)])
    out = {"what": name, "points": pos.tolist(), "value": ours.tolist(), "reference": ref.tolist(),
           "error": err.tolist(), "max_abs": float(np.max(np.abs(err[use]))) if use.any() else None,
           "rms": float(np.sqrt(np.mean(err[use] ** 2))) if use.any() else None, "scored_points": int(use.sum())}
    if skip:
        out["not_scored"] = [float(pos[k]) for k in skip]
    return out


def _scalar(value: float, ref: float) -> dict:
    return {"value": value, "reference": ref, "error": value - ref, "relative": (value - ref) / abs(ref)}


def _point(value, ref) -> dict:
    return {"value": list(value), "reference": list(ref),
            "distance": float(math.hypot(value[0] - ref[0], value[1] - ref[1]))}


def _lid_table(lid_x, lid_w, xs, ref) -> dict:
    ours = lagrange(lid_x, lid_w, xs)
    rel = (ours - np.asarray(ref)) / np.abs(np.asarray(ref))
    inner = (np.asarray(xs) > 0.1) & (np.asarray(xs) < 0.9)
    return {"points": list(map(float, xs)), "value": ours.tolist(), "reference": list(map(float, ref)),
            "relative": rel.tolist(), "max_rel": float(np.max(np.abs(rel))),
            "max_rel_inner": float(np.max(np.abs(rel[inner]))), "inner": "0.1 < x < 0.9 (corners left out)"}


def compare(re: float, m: dict) -> dict:
    """Errors of the measured state against every source that has this Re (our conventions throughout)."""
    re_key = int(round(re))
    lines = m["lines"]
    lid_x, lid_w = m["lid"]
    pr = m["primary"]
    out = {}
    if re_key in GHIA_U:
        yu = ghia_y(GHIA_U_POINTS)
        xv = ghia_y(GHIA_V_POINTS)
        skip_u = tuple(k for k, p in enumerate(GHIA_U_POINTS) if (re_key, p) in GHIA_SUSPECT_U)
        skip_v = tuple(k for k, p in enumerate(GHIA_V_POINTS) if (re_key, p) in GHIA_SUSPECT_V)
        psi, omega, centre = GHIA_PRIMARY[re_key]
        out["ghia"] = {
            "u_vertical": _profile("u on x = 1/2", yu, lagrange(lines["y"], lines["u"], yu), GHIA_U[re_key], skip_u),
            "v_horizontal": _profile("v on y = 1/2", xv, lagrange(lines["x"], lines["v"], xv), GHIA_V[re_key], skip_v),
            "lid_vorticity": _lid_table(lid_x, lid_w, GHIA_LID_X, GHIA_LID[re_key]),
            "primary": {"psi": _scalar(pr["psi"], psi), "omega": _scalar(pr["omega"], omega),
                        "centre": _point(pr["centre"], centre)},
            "suspect_misprints": {f"u k={p}": GHIA_SUSPECT_U[(re_key, p)] for p in GHIA_U_POINTS
                                  if (re_key, p) in GHIA_SUSPECT_U}
            | {f"v k={p}": GHIA_SUSPECT_V[(re_key, p)] for p in GHIA_V_POINTS if (re_key, p) in GHIA_SUSPECT_V},
        }
    bot = botella_in_our_frame(re_key)
    if bot:
        b = {"frame": "mirrored onto ours: x -> 1 - x, u -> -u, psi -> -psi"}
        if "u_vertical" in bot:
            y, ref = bot["u_vertical"]
            b["u_vertical"] = _profile("u on x = 1/2", y, lagrange(lines["y"], lines["u"], y), ref)
            x, ref = bot["v_horizontal"]
            b["v_horizontal"] = _profile("v on y = 1/2", x, lagrange(lines["x"], lines["v"], x), ref)
            order = np.argsort(bot["lid"][0])
            b["lid_vorticity"] = _lid_table(lid_x, lid_w, bot["lid"][0][order], bot["lid"][1][order])
            psi, omega, centre = bot["primary"]
            b["primary"] = {"psi": _scalar(pr["psi"], psi), "omega": _scalar(pr["omega"], omega),
                            "centre": _point(pr["centre"], centre)}
        b["extrema"] = {q: {"value": m[q][0], "reference": bot[q][0], "error": m[q][0] - bot[q][0],
                            "relative": (m[q][0] - bot[q][0]) / abs(bot[q][0]),
                            "position": m[q][1], "reference_position": bot[q][1],
                            "position_error": m[q][1] - bot[q][1]} for q in ("u_min", "v_max", "v_min")}
        if "omega_centre" in bot:
            b["omega_centre"] = _scalar(m["omega_centre"], bot["omega_centre"])
        if "lid_mid" in bot:
            b["lid_mid"] = _scalar(m["lid_mid"], bot["lid_mid"])
        out["botella"] = b
    if re_key in ERTURK_U:
        psi, omega, psi_x, omega_x, centre = ERTURK_PRIMARY[re_key]
        y, x = np.asarray(ERTURK_U_Y), np.asarray(ERTURK_V_X)
        out["erturk"] = {
            "u_vertical": _profile("u on x = 1/2", y, lagrange(lines["y"], lines["u"], y), ERTURK_U[re_key]),
            "v_horizontal": _profile("v on y = 1/2", x, lagrange(lines["x"], lines["v"], x), ERTURK_V[re_key]),
            "primary": {"psi": _scalar(pr["psi"], psi), "omega": _scalar(pr["omega"], -omega),
                        "psi_extrapolated": _scalar(pr["psi"], psi_x),
                        "omega_extrapolated": _scalar(pr["omega"], -omega_x),
                        "centre": _point(pr["centre"], centre)},
            "sign": "their omega is -1 times Ghia's: compared as -omega",
        }
    return out


def summary(cmp: dict) -> dict:
    """The headline numbers of :func:`compare`: profile max errors and primary-vortex relative errors per source."""
    out = {}
    for src, block in cmp.items():
        s = {}
        for key in ("u_vertical", "v_horizontal"):
            if key in block:
                s[key + "_max_abs"] = block[key]["max_abs"]
        if "lid_vorticity" in block:
            s["lid_max_rel_inner"] = block["lid_vorticity"]["max_rel_inner"]
        if "primary" in block:
            s["psi_rel"] = block["primary"]["psi"]["relative"]
            s["omega_rel"] = block["primary"]["omega"]["relative"]
            s["centre_distance"] = block["primary"]["centre"]["distance"]
            if "psi_extrapolated" in block["primary"]:
                s["psi_extrapolated_rel"] = block["primary"]["psi_extrapolated"]["relative"]
        if "extrema" in block:
            for q, e in block["extrema"].items():
                s[q + "_rel"] = e["relative"]
        out[src] = s
    return out


# ----------------------------------------------------------------------------- marching


def load_start(path, cfg: dict, parts: dict):
    """A kept field of another grid (:func:`save_state`) interpolated onto this one; the first step projects it."""
    from fluidcraft.cases.heat.cavity_natural_convection_2d import _sample

    z = np.load(path, allow_pickle=False)
    src = Grid(tuple(int(s) for s in z["shape"]), float(z["h"]), periodic=(False, False),
               ghost=tuple(int(g) for g in z["ghost"]))
    grid = cfg["grid"]
    uu = []
    for d, off in ((0, (0.0, 0.5)), (1, (0.5, 0.0))):
        uu.append(jnp.asarray(_sample(src, z[f"u{d}"], grid.faces(d), off)))
    return parts["fill"](tuple(uu)), float(z["t"]) if "t" in z else 0.0


def save_state(out_dir, name: str, cfg: dict, u, t: float, nodes: dict) -> str:
    folder = Path(out_dir) / "fields"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.npz"
    grid = cfg["grid"]
    np.savez_compressed(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), shape=np.asarray(grid.shape),
                        ghost=np.asarray(grid.ghost), h=cfg["h"], n=cfg["n"], re=cfg["re"], t=t,
                        psi=nodes["psi"].astype(np.float32), omega=nodes["omega"].astype(np.float32))
    return str(path)


def simulate(cfg: dict, parts: dict, u=None, t_max: float | None = None, t_min: float = 5.0,
             steady: float = STEADY, mode: str = "steady", average: float = AVERAGE,
             chunk_time: float = CHUNK_TIME, log=None) -> dict:
    """March from ``u`` (rest by default) in chunks.

    ``mode="steady"``: until the steady criterion holds or ``t_max``.
    ``mode="average"``: to ``t_max``; the velocity is averaged over the steps after ``t_max - average``.
    ``mode="fixed"``: to ``t_max``, no criterion (the quick run).
    """
    grid, dt = cfg["grid"], cfg["dt"]
    if t_max is None:
        t_max = T_MAX.get(int(round(cfg["re"])), 1500.0)
    per_chunk = max(1, int(math.ceil(min(chunk_time, t_max) / dt)))
    span = per_chunk * dt
    if per_chunk not in parts["runners"]:
        segment = parts["segment"]
        parts["runners"][per_chunk] = jax.jit(lambda u, phi, acc, t0, a: segment(u, phi, acc, t0, a, per_chunk))
    run = parts["runners"][per_chunk]
    u = parts["start_u"] if u is None else u
    phi = jnp.zeros(grid.shape)
    zero = (jnp.zeros(grid.shape), jnp.zeros(grid.shape))
    acc, acc_steps = zero, 0
    now, steps, met, stopped = 0.0, 0, 0, "t_max"
    it_max, it_sum, history, seconds = 0, 0, [], 0.0
    wall = time.perf_counter()
    avg_from = t_max - average if mode == "average" else math.inf
    while now < t_max - 1e-9:
        tick = time.perf_counter()
        prev = u
        u, phi, acc, added, im, isum = jax.block_until_ready(
            run(u, phi, acc, jnp.asarray(steps * dt), jnp.asarray(min(avg_from, 1e300))))
        if steps:
            seconds += time.perf_counter() - tick
        now += span
        steps += per_chunk
        acc_steps += int(added)
        it_max, it_sum = max(it_max, int(im)), it_sum + int(isum)
        rate = float(parts["change"](u, prev)) / span
        lines = centrelines(cfg, u)
        row = {"t": now, "change_per_time": rate, "u_min": float(lines["u"].min()), "v_max": float(lines["v"].max()),
               "v_min": float(lines["v"].min())}
        history.append(row)
        if not np.isfinite(rate):
            stopped = "not finite"
            break
        met = met + 1 if rate < steady else 0
        if log is not None and (len(history) % 20 == 0):
            log(f"  t={now:.1f} change/t={rate:.2e} u_min={row['u_min']:.5f} v_max={row['v_max']:.5f} "
                f"v_min={row['v_min']:.5f} ({seconds:.0f} s)")
        if mode == "steady" and met >= 3 and now >= t_min:
            stopped = "steady"
            break
    averaged = None
    if mode == "average" and acc_steps:
        averaged = parts["fill"](tuple(a / acc_steps for a in acc))
    return {"u": u, "averaged": averaged, "t_end": now, "steps": steps, "stopped": stopped,
            "steady": stopped == "steady",
            "change_per_time": history[-1]["change_per_time"] if history else None,
            "average_window": [avg_from, now] if averaged is not None else None, "averaged_steps": acc_steps,
            "cg_max": it_max, "cg_mean_per_solve": it_sum / max(2 * steps, 1),
            "ms_per_step": 1e3 * seconds / max(steps - per_chunk, 1), "wall_seconds": time.perf_counter() - wall,
            "history": history[-40:], "chunk_steps": per_chunk}


# ----------------------------------------------------------------------------- driver


def _clean(m: dict) -> dict:
    """The JSON part of :func:`measure_state` (no fields)."""
    return {"primary": m["primary"], "u_min": m["u_min"], "v_max": m["v_max"], "v_min": m["v_min"],
            "omega_centre": m["omega_centre"], "lid_mid": m["lid_mid"], "psi_lid_max": m["psi_lid_max"],
            "max_divergence": m["max_divergence"]}


def default_mode(re: float, quick: bool = False) -> str:
    """``fixed`` for the quick run, ``average`` (report only) from Re 7500, ``steady`` below."""
    return "fixed" if quick else ("average" if re >= UNSTEADY_FROM else "steady")


def run_one(re: float, n: int, out_dir=None, t_max=None, t_min: float = 5.0, steady: float = STEADY,
            mode: str | None = None, average: float = AVERAGE, cfl: float = COURANT, tol: float = TOL,
            conv: str | None = None, start=None, quick: bool = False, chunk_time: float = CHUNK_TIME,
            log=None) -> dict:
    """One lid-driven cavity run and its report."""
    cfg = configure(re, n, cfl, tol, conv)
    report_only = re >= UNSTEADY_FROM
    if mode is None:
        mode = default_mode(re, quick)
    if mode not in ("steady", "average", "fixed"):
        raise ValueError(f"unknown mode {mode!r}")
    if t_max is not None and mode == "average":
        average = min(average, t_max)
    parts = build(cfg)
    u0, t_start = None, 0.0
    if start is not None:
        u0, t_start = load_start(start, cfg, parts)
    name = f"ldc_re{re:g}_n{n}" + convection_option.suffix(cfg["convection"]) + ("_smoke" if quick else "")
    if log is not None:
        log(f"{name}: dt={cfg['dt']:.4g} courant={cfg['courant']:.3f} sigma={cfg['sigma']:.4f} mode={mode} "
            f"stored={cfg['grid'].shape}" + (f" start={start}" if start else ""))
    sim = simulate(cfg, parts, u0, t_max, t_min, steady, mode, average, chunk_time, log)
    field = sim["averaged"] if sim["averaged"] is not None else sim["u"]
    m = measure_state(cfg, field)
    cmp = compare(re, m)
    keep = {k: cfg[k] for k in ("re", "n", "h", "nu", "dt", "cfl", "tol", "courant", "sigma", "convection")}
    keep["stored"] = list(cfg["grid"].shape)
    report = {"case": "lid_driven_cavity_2d.run", "name": name, "config": keep, "mode": mode, "report_only": bool(report_only),
              "quick": bool(quick), "started_from": None if start is None else str(start), "t_start": t_start,
              "conventions": {"psi": "u = dpsi/dy, psi = 0 on the walls (primary < 0)",
                              "omega": "du/dy - dv/dx (Ghia's sign: positive at the primary centre and the lid)",
                              "lid": "y = 1 moving in +x at U = 1"},
              "run": {k: v for k, v in sim.items() if k not in ("u", "averaged")},
              "measured": _clean(m), "compare": cmp, "summary": summary(cmp),
              "finite": bool(sim["stopped"] != "not finite" and np.isfinite(m["max_divergence"])),
              "environment": heat_runs.environment()}
    if report_only:
        report["note"] = ("Re >= 7500: the sources' values are steady solutions; the flow is reported unsteady "
                          "from about Re 7400-8000 (Erturk et al. p. 755); compared with the time average, report only")
    convection_option.stamp(report)
    if out_dir is not None:
        report["field"] = save_state(out_dir, name, cfg, field, t_start + sim["t_end"], m["nodes"])
        heat_runs.write_report(out_dir, name, report)
    if log is not None:
        s = report["summary"]
        log(f"{name}: {sim['stopped']} t={sim['t_end']:.1f} steps={sim['steps']} {sim['ms_per_step']:.2f} ms/step "
            f"psi={m['primary']['psi']:.6f} omega={m['primary']['omega']:.5f} at {m['primary']['centre']} "
            f"div={m['max_divergence']:.1e} " + json.dumps(s))
    return report


# The knobs of run (fluidcraft.harness.knobs), the route of ``fluidcraft score --spec``: Re, the grids, the momentum
# scheme; the quick mode is N = 32 for one time unit (fixed, no criterion).
KNOBS = {"run": [
    Knob("re", "float", default=100.0, recorded=(100.0, 400.0, 1000.0, 2500.0), limits=(1.0, 20000.0),
         regime=lambda v: {"Re": v}, doc="Reynolds number U L / nu"),
    Knob("n", "ints", default=(128,), quick=(QUICK["n"],), role="resolution", recorded_range=(128, 512),
         limits=(8, 4096), doc="cells per side N (even), one run per value"),
    Knob("conv", "str", default=None, optional=True, choices=tuple(convection_option.NAMES), role="numerics",
         doc="convection scheme (None: the default of the reference layer)"),
    Knob("t", "float", default=None, quick=QUICK["t"], optional=True, role="run", limits=(0.01, 1e5),
         doc="end time (a cap for steady runs; None: T_MAX of the Reynolds number)"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score lid_driven_cavity_2d.run`` (or ``--spec case.toml``): one run from rest per grid of ``n`` with the values of
    ``KNOBS["run"]`` (``None``: the defaults; quick: N = 32 for one time unit). The report's ``runs`` are the reports
    of :func:`run_one` (``runs.<i>.measured.u_min.0``, ``runs.<i>.measured.primary.psi``, ...)."""
    k = knobs.values(KNOBS["run"], spec, quick)
    reps = [run_one(k["re"], int(n), t_max=k["t"], conv=k["conv"], quick=quick) for n in k["n"]]
    checks = {"finite": all(r["finite"] for r in reps),
              "divergence_free": all(r["measured"]["max_divergence"] < 1e-6 for r in reps)}
    return {"case": "lid_driven_cavity_2d.run", "impl": "ref", "quick": quick, "runs": reps, "checks": checks,
            "passed": all(checks.values())}


CASES = {"run": run}


KEYS = {"n": int, "re": float, "t": float, "tmin": float, "steady": float, "mode": str, "avg": float, "cfl": float,
        "tol": float, "conv": str, "start": str, "quick": int, "chunk": float}


def parse(spec: str) -> dict:
    """``n=128,re=1000[,t=..][,tmin=..][,steady=1e-6][,mode=steady|average|fixed][,avg=..][,cfl=0.25][,tol=1e-9]
    [,conv=central|quick|..][,start=<kept field .npz>][,quick=1][,chunk=1.0]``."""
    opts = {}
    for item in spec.split(","):
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in KEYS:
            raise ValueError(f"unknown key {key!r} in {spec!r}")
        opts[key] = KEYS[key](value.strip())
    quick = bool(opts.pop("quick", 0))
    if quick:
        opts.setdefault("n", QUICK["n"])
        opts.setdefault("re", 100.0)
        opts.setdefault("t", QUICK["t"])
    if "n" not in opts or "re" not in opts:
        raise ValueError(f"need n and re in {spec!r}")
    out = {"re": opts.pop("re"), "n": opts.pop("n"), "quick": quick}
    rename = {"t": "t_max", "tmin": "t_min", "avg": "average", "chunk": "chunk_time"}
    for key, value in opts.items():
        out[rename.get(key, key)] = value
    return out


@convection_option.entry
def main(argv=None) -> int:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="python -m fluidcraft.cases.flows.lid_driven_cavity_2d",
                                     description="lid_driven_cavity_2d: the 2D lid-driven square cavity against Ghia, Botella, Erturk")
    parser.add_argument("runs", nargs="+", help="n=128,re=1000[,key=value...] (see parse)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports, status = [], 0
    for spec in args.runs:
        o = parse(spec)
        rep = run_one(out_dir=args.out_dir, log=lambda s: print(s, file=sys.stderr, flush=True), **o)
        rep["spec"] = spec
        heat_runs.write_report(args.out_dir, rep["name"], rep)
        reports.append(rep)
        if not rep["finite"]:
            status = 1
    print(json.dumps(reports[0] if len(reports) == 1 else {"case": "lid_driven_cavity_2d.run", "runs": reports}, indent=1))
    return status


if __name__ == "__main__":
    sys.exit(main())
