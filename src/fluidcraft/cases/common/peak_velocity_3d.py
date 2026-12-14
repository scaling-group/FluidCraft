"""The largest speed component of a 3D run and where it is."""

from __future__ import annotations

import numpy as np


def peak_velocity(cfg, u) -> dict:
    """The largest speed component (in the slot's mean speed) and where it is (mm)."""
    grid = cfg["grid"]
    best = {"speed": -1.0}
    for d in range(3):
        a = np.abs(np.asarray(u[d]))
        if not np.all(np.isfinite(a)):
            return {"speed": float("nan"), "component": d}
        k = np.unravel_index(int(np.argmax(a)), a.shape)
        if a[k] > best["speed"]:
            best = {"speed": float(a[k]), "component": d,
                    "at_mm": [float((k[e] - grid.ghost[e] + (0.0 if e == d else 0.5)) * cfg["h_um"] * 1e-3)
                              for e in range(3)]}
    return best
