"""Save a run's state, and start a run from a saved state on another grid of the same case.

This serves the staged flow: run the coarse grid until the flow is established, then start a finer grid from that
state and run it for a short time only.

* ``FLUIDCRAFT_STATE_OUT=<path.npz>``: the run writes its final state there, and with
  ``FLUIDCRAFT_STATE_EVERY=<t>`` (time units of the case) also a checkpoint whenever another ``t`` has passed, to the
  same file. The arrays are copied to the host in the solver loop and written by a background thread.
* ``FLUIDCRAFT_INIT_FROM=<path.npz>``: the run interpolates that state onto its own grid (bilinear in 2D,
  trilinear in 3D, every staggered component from its own face positions), then projects it once, so the start is
  divergence-free. Time continues from the saved ``t``; ``FLUIDCRAFT_INIT_TIME=zero`` starts it from 0.
  A state of another case, another box or another body is refused; only the resolution may differ.

A state file holds the velocity components ``u0, u1[, u2]``, the pressure ``p`` where the case keeps one, ``t``,
the grid (``h``, ``ghost``, ``shape``) and ``meta``, a JSON string: the case, the box and the body (what must agree
for a restart), the cells per length and the case's knobs.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path

import numpy as np

ENV_OUT = "FLUIDCRAFT_STATE_OUT"
ENV_EVERY = "FLUIDCRAFT_STATE_EVERY"
ENV_INIT = "FLUIDCRAFT_INIT_FROM"
ENV_INIT_TIME = "FLUIDCRAFT_INIT_TIME"
ENV_NAMES = (ENV_OUT, ENV_EVERY, ENV_INIT, ENV_INIT_TIME)
NO_RESTART = "no restart yet for this case: FLUIDCRAFT_INIT_FROM and FLUIDCRAFT_STATE_OUT work for B22 and B18"


class RestartMismatch(ValueError):
    """A saved state of another case, box or body."""


def init_path(explicit=None):
    """The state to start from: ``explicit``, else ``FLUIDCRAFT_INIT_FROM``, else ``None``."""
    return explicit if explicit is not None else (os.environ.get(ENV_INIT) or None)


def init_time(saved_t: float) -> float:
    """The start time of a run from a state saved at ``saved_t``."""
    return 0.0 if os.environ.get(ENV_INIT_TIME, "").strip().lower() in ("0", "zero") else float(saved_t)


def refuse_unsupported(case: str) -> None:
    """For cases without a restart: refuse the variables rather than ignore them."""
    if os.environ.get(ENV_INIT) or os.environ.get(ENV_OUT):
        raise RuntimeError(f"{case}: {NO_RESTART}")


def check_same_case(meta: dict, case: str, box: dict, body, physics: dict | None = None) -> None:
    """Refuse a state of another case, box, body or physics (``physics``: values such as the Reynolds number
    and the configuration that must agree; only the resolution may differ)."""
    if meta.get("case") != case:
        raise RestartMismatch(f"the saved state is of case {meta.get('case')!r}, this run is {case!r}")
    old = meta.get("box") or {}
    for k, v in box.items():
        if k not in old or abs(float(old[k]) - float(v)) > 1e-9 * max(1.0, abs(float(v))):
            raise RestartMismatch(f"the saved state's box differs: {k} = {old.get(k)!r} there, {v!r} here; "
                                  "only the resolution may differ for a restart")
    if json.dumps(meta.get("body"), sort_keys=True) != json.dumps(body, sort_keys=True):
        raise RestartMismatch(f"the saved state's body differs: {meta.get('body')!r} there, {body!r} here")
    for k, v in (physics or {}).items():
        was = meta.get(k)
        same = (was == v) if not isinstance(v, (int, float)) or isinstance(v, bool) or was is None else \
            abs(float(was) - float(v)) <= 1e-9 * max(1.0, abs(float(v)))
        if not same:
            raise RestartMismatch(f"the saved state was run with {k} = {was!r}, this run has {v!r}: the physics "
                                  "differs, so the difference between the two would not be a grid error; start "
                                  "this case from its own first look")


def load(path) -> tuple[dict, dict]:
    """``(arrays, meta)`` of a state file."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return arrays, meta


def axes(h: float, ghost, shape, offset) -> list[np.ndarray]:
    """Sample positions of a stored array per direction: ``(i - ghost + offset) h``."""
    return [(np.arange(n) - g + o) * h for n, g, o in zip(shape, ghost, offset)]


def interpolate(values: np.ndarray, src_axes: list, points: tuple) -> np.ndarray:
    """Multilinear interpolation of ``values`` (on the tensor grid ``src_axes``) at ``points`` (arrays of one
    shape); constant beyond the ends."""
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator(src_axes, values, bounds_error=False, fill_value=None)
    pts = np.stack([np.clip(np.asarray(x), a[0], a[-1]) for x, a in zip(points, src_axes)], axis=-1)
    return f(pts.reshape(-1, len(src_axes))).reshape(np.shape(points[0]))


def velocity_onto(arrays: dict, grid) -> tuple[np.ndarray, ...]:
    """The saved velocity on the faces of ``grid``: component ``d`` from its own faces on the saved grid."""
    h0, g0, shape0 = float(arrays["h"]), [int(g) for g in arrays["ghost"]], [int(n) for n in arrays["shape"]]
    out = []
    for d in range(grid.ndim):
        src = axes(h0, g0, shape0, [0.0 if e == d else 0.5 for e in range(grid.ndim)])
        out.append(interpolate(arrays[f"u{d}"], src, grid.faces(d)))
    return tuple(out)


def project_start(u, grid, bc, imm, tol: float = 1e-10, maxiter: int = 500):
    """One weighted projection of a start field, as the step projects: the boundary values filled, the body's
    immersion applied, the outflow balanced, then ``u - mu G phi`` with ``D(mu G phi) = D u`` on the live cells.
    Returns the divergence-free field (boundary values filled)."""
    import jax.numpy as jnp

    from .ref import ops
    from .ref.bdim import mix
    from .ref.boundary import make_fill, make_outflow, poisson_weights
    from .ref.poisson import dead_cells, make_preconditioner, solve_weighted

    h = grid.h
    fill = make_fill(grid, bc)
    _, correct = make_outflow(grid, bc)
    mu = poisson_weights(imm, grid)
    live = jnp.logical_not(dead_cells(mu))
    field = correct(mix(fill(tuple(jnp.asarray(c) for c in u)), imm, h), live)
    div = jnp.where(live, ops.divergence(field, h) - imm.sigma, 0.0)
    phi, _, _ = solve_weighted(div, mu, h, tol=tol, maxiter=maxiter,
                               precond=make_preconditioner(mu, h, "mg", grid.periodic), periodic=grid.periodic)
    g = ops.gradient(phi, h)
    return fill(tuple(a - m * b for a, m, b in zip(field, mu, g)))


def live_divergence(u, grid, imm) -> float:
    """Largest ``|D u - sigma|`` h / max|u| over the live cells (the check of a projected start)."""
    import jax.numpy as jnp

    from .ref import ops
    from .ref.boundary import poisson_weights
    from .ref.poisson import dead_cells

    live = jnp.logical_not(dead_cells(poisson_weights(imm, grid)))
    div = jnp.where(live, ops.divergence(tuple(jnp.asarray(c) for c in u), grid.h) - imm.sigma, 0.0)
    scale = max(float(max(jnp.max(jnp.abs(c)) for c in u)), 1e-300)
    return float(jnp.max(jnp.abs(div))) * grid.h / scale


class Saver:
    """Writes states in the background: :meth:`due` after each chunk, :meth:`save` with host copies, :meth:`close`
    at the end (waits for the writes)."""

    def __init__(self, path, every: float | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every = every
        self._next = every
        self._queue: queue.Queue = queue.Queue()
        self.error = None
        self._thread = threading.Thread(target=self._work, name="fluidcraft-state", daemon=True)
        self._thread.start()

    @classmethod
    def from_env(cls, explicit=None):
        path = explicit if explicit is not None else os.environ.get(ENV_OUT)
        if not path:
            return None
        try:
            every = float(os.environ[ENV_EVERY]) if os.environ.get(ENV_EVERY) else None
        except ValueError:
            every = None
        return cls(path, every if every and every > 0 else None)

    def due(self, t: float) -> bool:
        """Whether a checkpoint is due at time ``t`` (run time since the start of this run)."""
        return self._next is not None and t >= self._next - 1e-9

    def save(self, arrays: dict, meta: dict, t: float) -> None:
        """Queue one state: ``arrays`` host copies (they are not copied again), ``meta`` JSON-serialisable."""
        if self.every is not None:
            while self._next is not None and t >= self._next - 1e-9:
                self._next += self.every
        self._queue.put((arrays, dict(meta, t=t), t))

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            arrays, meta, t = job
            try:
                tmp = self.path.with_name(self.path.name + ".tmp.npz")
                np.savez(tmp, meta=np.asarray(json.dumps(meta)), t=np.asarray(t, dtype=np.float64), **arrays)
                os.replace(tmp, self.path)
            except Exception as e:                     # a checkpoint must never stop the run
                self.error = f"{type(e).__name__}: {e}"

    def close(self) -> str | None:
        """Wait for the queued writes; returns the last error, if any."""
        self._queue.put(None)
        self._thread.join()
        return self.error


def grid_arrays(grid) -> dict:
    return {"h": np.asarray(grid.h, dtype=np.float64), "ghost": np.asarray(grid.ghost), "shape": np.asarray(grid.shape)}
