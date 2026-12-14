"""Frame files of the 3D eel for pictures and movies (written by :mod:`fluidcraft.cases.bodies.eel_3d` and
:mod:`fluidcraft.cases.bodies.eel_school_3d`, rendered by ``examples/showcases/fish/render_swim.py``).

A frame is a window of the fields that follows the body, gathered periodically from the box, with the
indices kept unwrapped so that a reader needs no knowledge of the box: sample ``i`` of an array with
first index ``s`` and offset ``o`` (0 on a face or corner, 1/2 at a centre) sits at ``(s + i + o) h``
in coordinates in which the body centre is at ``xc``. Arrays of one frame:

* ``wz`` (float32): the vertical vorticity ``d_x u_y - d_y u_x`` on the cell layer ``k_mid`` that holds
  the body centre, at the cell corners ``(i, j)`` of the horizontal plane (the exact curl of the
  staggered velocity, no averaging), first corner ``wz_start``; it covers the whole computational
  domain in x and y (one period of a periodic box, starting at the view window), so that the box
  can be drawn as the solver sees it;
* ``q`` (float16): the Q criterion ``-(1/2) d_i u_j d_j u_i`` at the cell centres (velocity gradient
  from face differences on the diagonal and from centred differences of the face averages off it),
  first cell ``q_start``; ``wzc`` (float16): the vertical vorticity at the same centres;
* ``sdf`` (float32): the signed distance of the body (positive in the fluid) at the cell centres of
  the body window of the reference geometry, first cell ``sdf_start``;
* ``meta``: a JSON string (gait, cells per length, box, ``h``, ``t``, ``step``, ``xc``, ``yaw``,
  ``k_mid``, the view window, where the frame comes from, and ``domain``: the ``cells`` of the
  computational domain, the unwrapped index ``start`` of its first cell and which directions are
  ``periodic``; ``reference_frame``: the frame in which the velocities are measured).

"""

from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import swimmer3d
from fluidcraft.cases.bodies import eel_reference_3d
from fluidcraft.cases.common import field_frames_3d
from fluidcraft.cases.common import eel_setup_3d

VIEW = "-1.0:3.5,-1.0:1.0,-0.5:0.5"
parse_view = field_frames_3d.parse_view


_PLACED = {}


def body_sdf(s: dict, xc, yaw: float, t: float, chunk: int = 65536):
    """Signed distance at the cell centres of the body window (as ``measure``'s) and its first cell."""
    sw, h, window = s["sw"], s["h"], s["measure"].window
    key = id(sw)
    if key not in _PLACED:
        _PLACED[key] = jax.jit(lambda x, y, z, a, tt: swimmer3d.placed(sw, (x, y, z), a, tt))
    start = [int(math.floor(xc[e] / h - 0.5 * window[e])) for e in range(3)]
    axes = [(start[e] + np.arange(window[e]) + 0.5) * h for e in range(3)]
    pts = np.stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")], axis=1)
    lab = _PLACED[key](*(jnp.asarray(float(c)) for c in xc), jnp.asarray(float(yaw)), jnp.asarray(float(t)))
    sd = eel_reference_3d.evaluate_distance(pts, lab, nodes=sw.nodes, chunk=chunk)
    return np.asarray(sd.dist).reshape(window).astype(np.float32), start


def zones(fringe) -> list:
    """The damping zones of a following window (``fluidcraft.ref.fringe.Fringe``) as the frame files record them."""
    if fringe is None:
        return []
    return [{"axis": e, "offset": float(a), "width": float(w), "tau": float(fringe.tau), "label": "damping zone"}
            for e, (a, w) in enumerate(zip(fringe.ahead, fringe.width)) if a is not None]


def window_view(fringe, box, default):
    """The picture window of a following window: from the middle of each zone, one box length on."""
    view = [tuple(v) for v in default]
    if fringe is not None:
        for e, a in enumerate(fringe.ahead):
            if a is not None:
                lo = float(a) if a < 0.0 else float(a) - box[e]
                view[e] = (lo, lo + box[e])
    return tuple(view)


def write_frame(path: str, s: dict, u, layout: str, xc, yaw: float, t: float, step: int, view=None,
                fringe=None, **meta) -> dict:
    """One frame file of the eel from the velocity ``u`` (three whole-box arrays in ``layout``); returns the timings."""
    view = parse_view(VIEW) if view is None else view
    if fringe is not None:
        meta = dict(meta, zones=zones(fringe), fringe=fringe.label())
    t0 = time.perf_counter()
    sdf, sdf_start = body_sdf(s, xc, yaw, t)
    seconds = time.perf_counter() - t0
    tm = field_frames_3d.save_frame(path, u, layout, s["h"], xc, view, t, sdf=sdf, sdf_start=sdf_start, gait=s["gait"],
                           res=s["res"], box=list(s["box"]), length=eel_setup_3d.LENGTH, period=eel_setup_3d.PERIOD, nu=eel_setup_3d.NU,
                           step=int(step), yaw=float(yaw),
                           boundary="periodic box" if fringe is None else "following window", **meta)
    return {**tm, "sdf": seconds}


def _source() -> dict:
    out = {"pid": os.getpid()}
    try:
        root = Path(__file__).resolve().parents[3]
        out["commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                       text=True, timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        out["commit"] = None
    return out


