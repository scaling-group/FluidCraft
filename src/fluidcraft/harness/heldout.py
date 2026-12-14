"""Smooth random fields of ``fluidcraft gate``, drawn at run time from a nonce, so that a candidate cannot know them
in advance (docs/harness.md, "gate"). NumPy only: :func:`smooth_field` takes a ``numpy.random.Generator`` and
returns a plain array; the gate records the nonce and each draw's seed in the certificate, so any draw can be
repeated with ``fluidcraft gate --seed <nonce>``. The lockstep comparisons of a composition start from such
fields (:func:`fluidcraft.harness.compose.lockstep.noise`).
"""

from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


def _wavevectors(rng, dim: int, count: int, kmax: int) -> np.ndarray:
    out = []
    while len(out) < count:
        n = rng.integers(-kmax, kmax + 1, size=dim)
        if np.any(n != 0) and not any(np.array_equal(n, m) or np.array_equal(n, -m) for m in out):
            out.append(n)
    return np.array(out, dtype=np.int64)


def smooth_field(rng: np.random.Generator, shape, modes: int = 4, amplitude: float = 1.0) -> np.ndarray:
    """A smooth, periodic random field on the index grid of ``shape`` (float64), maximum about ``amplitude``."""
    shape = tuple(int(n) for n in shape)
    idx = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float64) / n for n in shape], indexing="ij"), axis=-1)
    n = _wavevectors(rng, len(shape), modes, 3)
    field = np.cos(TWO_PI * idx @ n.T.astype(np.float64) + rng.uniform(0, TWO_PI, modes)) @ rng.normal(size=modes)
    peak = np.max(np.abs(field))
    return amplitude * field / (peak if peak > 0 else 1.0)
