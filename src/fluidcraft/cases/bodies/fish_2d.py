"""B16: the 2D fish of Novati et al. (2017) and Verma et al. (2018), swimming freely, Re = 5000.

Definition (Verma et al. 2018, eqs. 13-14):

* midline curvature ``k(s, t) = A(s) sin(2 pi t / T - 2 pi s / L)``, ``A``
  linear from ``0.82 / L`` at the head to ``5.7 / L`` at the tail; the
  midline is integrated from the curvature (inextensible), head at ``s = 0``;
* half width as the B5 eel (``w_h = s_b = 0.04 L``, ``s_t = 0.95 L``,
  ``w_t = 0.01 L``);
* ``Re = L^2 / (nu T) = 5000``, neutrally buoyant, from rest in quiescent
  fluid, heading towards -x, in the periodic box of B5;
* the curvature amplitude ramps up over the first period with the smooth
  ramp of B5. The papers' start-up is not in the text available here, so the
  transient is not comparable; the cycle-averaged speed after it is.

The definitions (:func:`fish`, :data:`NU`, :data:`WINDOW`) are shared with the
tests and checks of the moving-body steps.
"""

from __future__ import annotations

from fluidcraft.cases.bodies import eel_uniform_2d
from fluidcraft.geometry.swimmers2d import A_HEAD, A_TAIL, fish  # noqa: F401  (read as fish_2d.<name>)
from fluidcraft.geometry.swimmers2d import fish_curvature as curvature  # noqa: F401

RE = 5000.0
NU = eel_uniform_2d.LENGTH**2 / (RE * eel_uniform_2d.PERIOD)
T_END = 10.0
WINDOW = (8.0, 10.0)


