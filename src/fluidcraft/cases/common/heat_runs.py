"""Shared pieces of the heat-transfer benchmarks."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import jax
import numpy as np


def norms(diff) -> dict:
    """L1 (mean absolute), L2 (root mean square) and maximum of an error sample."""
    d = np.asarray(diff, dtype=np.float64).ravel()
    if d.size == 0:
        return {"l1": float("nan"), "l2": float("nan"), "linf": float("nan"), "count": 0}
    return {"l1": float(np.mean(np.abs(d))), "l2": float(np.sqrt(np.mean(d * d))),
            "linf": float(np.max(np.abs(d))), "count": int(d.size)}


def environment() -> dict:
    return {"jax": jax.__version__, "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()], "host": platform.node(),
            "x64": bool(jax.config.jax_enable_x64)}


def save_field(out_dir, name: str, **arrays) -> str | None:
    """Keep arrays of a run for its picture: ``<out_dir>/fields/<name>.npz`` (float32 fields)."""
    if out_dir is None:
        return None
    folder = Path(out_dir) / "fields"
    folder.mkdir(parents=True, exist_ok=True)
    packed = {}
    for key, value in arrays.items():
        a = np.asarray(value)
        packed[key] = a.astype(np.float32) if a.dtype == np.float64 and a.ndim >= 2 else a
    path = folder / f"{name}.npz"
    np.savez_compressed(path, **packed)
    return str(path)


def write_report(out_dir, name: str, report: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return path


def march(step, steps: int, mask=None):
    """``run(T, u0, u1, t0, dt) -> (T, t, lowest, highest, iterations)`` over ``steps`` steps of ``step`` in one compiled loop.

    ``lowest`` and ``highest`` are the smallest and the largest temperature seen at the end of any
    step over the cells of ``mask`` (the cells with an unknown; ghost values mirror the side
    conditions and are no temperatures of the fluid), ``iterations`` the largest CG count.
    """
    jnp = jax.numpy

    def low(temp):
        return temp.min() if mask is None else jnp.where(mask, temp, jnp.inf).min()

    def high(temp):
        return temp.max() if mask is None else jnp.where(mask, temp, -jnp.inf).max()

    def run(t, u0, u1, time, dt):
        def body(_, carry):
            temp, now, lo, hi, worst = carry
            temp, iters = step(temp, u0, u1, now)
            return (temp, now + dt, jnp.minimum(lo, low(temp)), jnp.maximum(hi, high(temp)),
                    jnp.maximum(worst, iters.max()))

        start = (t, time, low(t), high(t), jnp.zeros((), dtype=jnp.int32))
        return jax.lax.fori_loop(0, steps, body, start)

    return jax.jit(run)
