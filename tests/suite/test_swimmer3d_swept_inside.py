"""Points far behind the tail tip are not inside the swept body."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.common import eel_setup_3d
from fluidcraft.ref import swimmer3d

jax.config.update("jax_enable_x64", True)


def _lab(gait, xc, yaw, t):
    sw = eel_setup_3d.swimmer(gait)
    return sw, swimmer3d.placed(sw, tuple(jnp.asarray(float(c)) for c in xc), jnp.asarray(float(yaw)), jnp.asarray(float(t)))


def test_point_behind_the_tail_is_outside():
    h = 1.0 / 16
    sw, lab = _lab("carling", (2.75 - 2.1 * h, 1.0 + 1.4 * h, 0.5 - 0.3 * h), -0.1, 0.8125)
    p = [jnp.asarray([v]) for v in (3.71875, 1.40625, 0.5)]
    d = float(swimmer3d.swept_distance(*p, lab, sw).dist[0])
    assert d > 0.0
    assert abs(abs(d) - 0.6198979422756766) < 1e-12


@pytest.mark.parametrize("gait", ["carling", "kern_fast"])
@pytest.mark.parametrize("t", [0.3, 1.25, 2.6])
def test_midline_points_stay_inside(gait, t):
    sw, lab = _lab(gait, (1.0, 1.0, 0.5), 0.2, t)
    s = np.linspace(0.05, 0.95, 37)
    ds = sw.ds
    k = np.clip(np.floor(s / ds).astype(int), 0, lab.midline.shape[1] - 2)
    m = np.asarray(lab.midline)
    frac = (s - k * ds) / ds
    px = m[0, k] + frac * (m[0, k + 1] - m[0, k])
    py = m[1, k] + frac * (m[1, k + 1] - m[1, k])
    pz = np.full_like(px, 0.5)
    d = np.asarray(swimmer3d.swept_distance(jnp.asarray(px), jnp.asarray(py), jnp.asarray(pz), lab, sw).dist)
    assert np.all(d < 0.0)
