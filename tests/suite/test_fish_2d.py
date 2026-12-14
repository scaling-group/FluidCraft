"""B16 kinematics: the curvature wave of Verma et al. (2018) on an inextensible midline."""

import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import fish_2d
from fluidcraft.ref import swimmer2d


def test_curvature_amplitude_and_wave():
    s = jnp.asarray([0.0, 0.5, 1.0])
    # after the ramp, at t = 1.25: sin(2 pi (1.25 - s)) = 1, -1, 1 at s = 0, 1/2, 1
    k = np.asarray(fish_2d.curvature(s, 1.25))
    np.testing.assert_allclose(k, [fish_2d.A_HEAD, -(fish_2d.A_HEAD + fish_2d.A_TAIL) / 2.0, fish_2d.A_TAIL],
                               rtol=1e-12)
    assert float(jnp.max(jnp.abs(fish_2d.curvature(s, 0.0)))) == 0.0     # straight at rest


def test_fish_midline_is_inextensible_and_follows_the_curvature():
    sw = fish_2d.fish(0.005)
    frame, _ = swimmer2d.kinematics(sw, 1.4)
    r, theta = np.asarray(frame.midline), np.asarray(frame.angle)
    ds = np.diff(sw.s)
    chord = np.hypot(np.diff(r[0]), np.diff(r[1]))
    assert np.max(np.abs(chord / ds - 1.0)) < 1e-4                  # chords of a unit-speed curve
    mid = 0.5 * (sw.s[1:] + sw.s[:-1])
    kappa = np.diff(theta) / ds
    np.testing.assert_allclose(kappa, np.asarray(fish_2d.curvature(jnp.asarray(mid), 1.4)), atol=2e-3)
