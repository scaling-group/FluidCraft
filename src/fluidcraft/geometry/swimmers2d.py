"""The midlines and outlines of the classic 2D swimmers, shared by the reference layer's cases and the CUDA layer.

* the eel of Kern & Koumoutsakos (2006) (case ``eel_uniform_2d``): half width :func:`eel_width`, lateral displacement
  :func:`eel_lateral`, on the midline ``x = s`` (``"type10"``) or on an inextensible midline
  (``"inextensible"``, ``theta = arcsin dy/ds``); :data:`DEFAULT_KINEMATICS` names the one taken when none is given;
* the fish of Novati et al. (2017) and Verma et al. (2018) (case ``fish_2d``): the eel's outline on a midline
  integrated from the curvature :func:`fish_curvature`.

Lengths in units of the body length ``L``, times in units of the swimming period ``T``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import swimmer2d

LENGTH, PERIOD = 1.0, 1.0
AMPLITUDE = 0.125 * LENGTH
RAMP_PERIODS = 1.0
W_H, S_B, S_T, W_T = 0.04, 0.04, 0.95, 0.01
A_HEAD, A_TAIL = 0.82, 5.7     # curvature amplitude of the fish at the head and at the tail, times L


def eel_width(s):
    """Half width of the Kern 2D eel (make_eel_mesh.py), numpy, ``s`` in units of L."""
    s = np.asarray(s, dtype=np.float64)
    head = np.sqrt(np.maximum(2.0 * W_H * s - s * s, 0.0))
    body_ = W_H - (W_H - W_T) * (s - S_B) / (S_T - S_B)
    tail = W_T * (LENGTH - s) / (LENGTH - S_T)
    return np.where(s < S_B, head, np.where(s < S_T, body_, np.maximum(tail, 0.0)))


def eel_lateral(s, t):
    """Lateral displacement of the midline (wall_mov.c type 10, phase 0)."""
    tau = t / PERIOD
    ramp = swimmer2d.smooth_ramp(tau / RAMP_PERIODS)
    return (AMPLITUDE * (s / LENGTH + 0.03125) / 1.03125
            * jnp.sin(2.0 * jnp.pi * (s / LENGTH - tau)) * ramp)


def _inextensible_angle(s, t):
    _, y_s = jax.jvp(lambda ss: eel_lateral(ss, t), (s,), (jnp.ones_like(s),))
    return jnp.arcsin(y_s)


# The midline of the eel when none is named: "type10" (x = s) or "inextensible" (theta = arcsin dy/ds).
DEFAULT_KINEMATICS = "inextensible"


def eel(h: float, kinematics: str | None = None) -> swimmer2d.Swimmer2D:
    """The eel with midline points spaced by about h / 2 along its outline (``kinematics`` ``None``:
    ``DEFAULT_KINEMATICS``)."""
    kinematics = DEFAULT_KINEMATICS if kinematics is None else kinematics
    s = swimmer2d.arc_samples(eel_width, LENGTH, 0.5 * h)
    w = eel_width(s)
    w[0] = 0.0
    w[-1] = 0.0
    if kinematics == "type10":
        midline = swimmer2d.displacement_midline(eel_lateral)
    elif kinematics == "inextensible":
        midline = swimmer2d.angle_midline(_inextensible_angle)
    else:
        raise ValueError(f"unknown kinematics {kinematics!r}")
    return swimmer2d.Swimmer2D(s, w, midline)


def fish_curvature(s, t):
    """``A(s) sin(2 pi t / T - 2 pi s / L)`` times the start-up ramp."""
    amp = (A_HEAD + (A_TAIL - A_HEAD) * s / LENGTH) / LENGTH
    ramp = swimmer2d.smooth_ramp(t / (RAMP_PERIODS * PERIOD))
    return amp * jnp.sin(2.0 * jnp.pi * (t / PERIOD - s / LENGTH)) * ramp


def fish(h: float) -> swimmer2d.Swimmer2D:
    s = swimmer2d.arc_samples(eel_width, LENGTH, 0.5 * h)
    w = eel_width(s)
    w[0] = 0.0
    w[-1] = 0.0
    return swimmer2d.Swimmer2D(s, w, swimmer2d.curvature_midline(fish_curvature))
