"""Error norms and observed orders of accuracy."""

from __future__ import annotations

import numpy as np


def error_norms(numeric, exact) -> tuple[float, float]:
    """RMS and maximum error over all points of all components."""
    diffs = np.concatenate([(np.asarray(n) - np.asarray(e)).ravel()
                            for n, e in zip(numeric, exact)])
    return float(np.sqrt(np.mean(diffs * diffs))), float(np.max(np.abs(diffs)))


def observed_orders(errors, ratio: float = 2.0) -> list[float]:
    """``log(e_k / e_{k+1}) / log(ratio)`` for consecutive refinements."""
    e = np.asarray(errors, dtype=float)
    return [float(np.log(e[k] / e[k + 1]) / np.log(ratio)) for k in range(len(e) - 1)]
