"""The self-propelled 2D eel of :mod:`fluidcraft.cases.bodies.eel_uniform_2d` on a nested grid that follows it.

The eel, its inextensible midline (``eel_uniform_2d.eel(h, "inextensible")``, the ``arcsin`` midline), the time
step rule (CFL 0.25 on the finest spacing), the box (10.24 L x 3.84 L, periodic) and the following
window (damping zone 3 L ahead of the centre, 0.5 L thick, tau = 0.1 T) are those of the uniform runs
of ``eel_uniform_2d``. The coarsest level is that uniform grid; ``levels`` refinements halve
the spacing in boxes around the body (:func:`layout`), and the nest follows the body by whole cells
of the coarsest level (:class:`fluidcraft.ref.nested_body.NestedBody`). With ``levels = 0`` the run is the
uniform one.

Cases (``fluidcraft score eel_2d.run --out file.json``):

* ``run``: the swims of ``FLUIDCRAFT_EEL_2D_RUNS``, each ``base_h:levels[:t_end][/pad=P][/behind=F][/reflux=1]
  [/solver=composite|uniform][/follow=0][/mid=type10][/measure=band][/method=bicgstab][/tol=1e-6][/pieces=1]`` (default ``0.04:1:0.5`` with ``--quick``).

Free-swimming speeds are reported, not judged. The solver checks of this nest are in ``tests/checks``:
``eel_2d_lockstep`` (one level against the uniform coupled step), ``eel_2d_added_mass`` (the coupling's Jacobian,
nested against uniform) and ``eel_2d_geometry_timing`` (time of one geometry measurement).
"""

from __future__ import annotations

import json
import math
import os
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import swimmer2d, nested
from fluidcraft.ref.fringe import Fringe
from fluidcraft.ref.swimmer2d import make_measure_band
from fluidcraft.ref.free_body import DeformingBody
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.nested_body import Follow, NestedBody
from fluidcraft.cases.bodies import eel_uniform_2d
from fluidcraft.cases.common import field_snapshots

BOX = eel_uniform_2d.BOX
FRINGE = Fringe(ahead=(-3.0, None), width=(0.5, 0.5), tau=0.1)
# Reach of the outline from the body centre in the lab orientation, over a whole uniform swim with the
# arcsin midline (h = 0.02, K4B.json rows[1] history: x in [-0.390, 0.610], y in
# [-0.162, 0.115], yaw between -6.6 and 2.1 degrees), rounded up; the lateral reach is taken on both sides.
ENVELOPE = {"ahead": 0.40, "behind": 0.62, "side": 0.18}
PAD_CELLS = 16                 # cells of its own spacing that each level reaches beyond the envelope
BEHIND = 2.0                   # ... times this behind the tail
CLEARANCE_CELLS = 5.0          # the outline stays this many finest cells inside the finest box (band 1, stencils, margin)

# uniform grid, 2D device step (k3_hybrid_e1p), arcsin midline, window 10.24 L with the zone 3 L ahead:
# an earlier run, K4M.json rows[5], [8], [11] (mean_forward_speed_8_11.5, mean_forward_speed, ms_per_step)
DEVICE_UNIFORM = {0.02: {"u_8_11.5": 0.4358002574670472, "u_9.5_11.5": 0.43725979602734544, "ms_per_step": 3.201,
                         "cells": 512 * 192},
                  0.01: {"u_8_11.5": 0.4961368531213634, "u_9.5_11.5": 0.4970318411312835, "ms_per_step": 5.329,
                         "cells": 1024 * 384},
                  0.005: {"u_8_11.5": 0.5237309085883249, "u_9.5_11.5": 0.5244820018883567, "ms_per_step": 10.933,
                          "cells": 2048 * 768}}


# --------------------------------------------------------------------------- the nest

def _reduced(n: int) -> int:
    while n % 2 == 0 and n >= 8:
        n //= 2
    return n


def nice(n: int, coarsest: int = 25) -> int:
    """Smallest even size >= n that the patch V-cycle halves down to at most ``coarsest`` cells."""
    n += n % 2
    while _reduced(n) > coarsest:
        n += 2
    return n


def layout(base_h: float, levels: int, box=BOX, anchor=None, pad: float = PAD_CELLS, behind: float = BEHIND,
           envelope=None, ghost: int = 2):
    """The nest for ``levels`` refinements of the periodic base grid, and a description of its boxes.

    The box of the refinement with spacing ``h`` covers, about the anchor (the body centre in grid
    coordinates): the envelope of the outline, half a base cell (the slack of the whole-cell
    following) and ``pad`` cells of ``h`` ahead and to the sides, ``behind * pad`` behind; rounded
    outwards to the lines of its parent, kept ``nested.MARGIN`` parent cells inside the parent, and
    enlarged (behind and to both sides) until its stored size halves down to a small coarsest
    level. The body heads towards -x.
    """
    envelope = ENVELOPE if envelope is None else envelope
    coarse = Grid((int(round(box[0] / base_h)), int(round(box[1] / base_h))), base_h)
    if anchor is None:
        anchor = (box[0] - eel_uniform_2d.START_FROM_RIGHT, 0.5 * box[1])
    edges = {}                                  # refinement j -> ((lo_x, lo_y), (hi_x, hi_y)) in units of its parent spacing
    inner = None
    for j in range(levels, 0, -1):
        hp = base_h / 2 ** (j - 1)
        h = 0.5 * hp
        slack = 0.5 * base_h
        lo_des = (anchor[0] - envelope["ahead"] - slack - pad * h, anchor[1] - envelope["side"] - slack - pad * h)
        hi_des = (anchor[0] + envelope["behind"] + slack + behind * pad * h,
                  anchor[1] + envelope["side"] + slack + pad * h)
        lo = [int(math.floor(v / hp + 1e-9)) for v in lo_des]
        hi = [int(math.ceil(v / hp - 1e-9)) for v in hi_des]
        if inner is not None:                   # the finer box, in units of h, at least MARGIN of this level's cells inside
            for e in range(2):
                lo[e] = min(lo[e], (inner[0][e] - nested.MARGIN) // 2)
                hi[e] = max(hi[e], -((-(inner[1][e] + nested.MARGIN)) // 2))
        for e in range(2):
            ext = hi[e] - lo[e]
            extra = (nice(2 * ext + 2 * ghost) - 2 * ghost) // 2 - ext
            if e == 0:
                hi[e] += extra
            else:
                lo[e] -= extra // 2
                hi[e] += extra - extra // 2
        edges[j] = (tuple(lo), tuple(hi))
        inner = edges[j]
    boxes, origin = [], (0, 0)                  # origin of the parent's interior in units of the parent spacing
    for j in range(1, levels + 1):
        lo, hi = edges[j]
        boxes.append((tuple(a - o for a, o in zip(lo, origin)), tuple(b - a for a, b in zip(lo, hi))))
        origin = tuple(2 * a for a in lo)
    nst = nested.nest(coarse, boxes, ghost=ghost)
    info = []
    for l, grid in enumerate(nst.grids):
        lo = nst.origins[l]
        hi = tuple(o + c * grid.h for o, c in zip(lo, grid.cells))
        row = {"level": l, "h": grid.h, "cells": list(grid.cells), "stored": list(grid.shape),
               "valid_cells": int(nested.valid_cells(nst, l).sum())}
        if l < nst.levels - 1:
            row.update({"box_rel_anchor": [[lo[0] - anchor[0], hi[0] - anchor[0]], [lo[1] - anchor[1], hi[1] - anchor[1]]],
                        "beyond_envelope": {"ahead": anchor[0] - envelope["ahead"] - lo[0],
                                            "behind": hi[0] - anchor[0] - envelope["behind"],
                                            "side_low": anchor[1] - envelope["side"] - lo[1],
                                            "side_high": hi[1] - anchor[1] - envelope["side"]}})
        info.append(row)
    return nst, {"anchor": list(anchor), "envelope": dict(envelope), "pad_cells": pad, "behind": behind,
                 "levels": info, "cells_composite": nst.cells(), "cells_stored": nst.stored(),
                 "cells_uniform_at_finest": int(round(box[0] / nst.grids[0].h)) * int(round(box[1] / nst.grids[0].h))}


# --------------------------------------------------------------------------- one run


def make_run(base_h: float, levels: int, box=BOX, pad: float = PAD_CELLS, behind: float = BEHIND,
             solver: str | None = None, follow_nest: bool | None = None, fringe=FRINGE, reflux: bool = False,
             midline: str = "arcsin", swimmer=None, force=(0.0, 0.0, 0.0), density: float = 1.0,
             tol: float = 1e-10, envelope=None, method: str = "fgmres", anchor=None, measure_kind: str = "window",
             fac: str = "post"):
    """The nest, the stepper and the start of one run; ``solver`` defaults to the uniform CG without
    refinement and the composite solver with it, ``follow_nest`` to following whenever there is a patch."""
    nst, info = layout(base_h, levels, box, anchor=anchor, pad=pad, behind=behind, envelope=envelope)
    h0 = nst.grids[0].h
    if swimmer is None:
        swimmer = eel_uniform_2d.eel(h0, "inextensible" if midline == "arcsin" else midline)
    if measure_kind == "window":
        measure = swimmer2d.make_measure(nst.grids[0], swimmer, eps=h0)
    elif measure_kind == "band":           # the same data, evaluated only on the tiles near the body
        measure = make_measure_band(nst.grids[0], swimmer, eps=h0)
    else:
        raise ValueError(f"measure_kind must be window or band, got {measure_kind!r}")
    m = eel_uniform_2d.steps_per_period(h0)
    dt = eel_uniform_2d.PERIOD / m
    dbody = DeformingBody(measure, density, tuple(force), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    solver = ("uniform" if levels == 0 else "composite") if solver is None else solver
    follow_nest = levels > 0 if follow_nest is None else follow_nest
    anchor = tuple(info["anchor"])
    nb = NestedBody(nst, eel_uniform_2d.NU, dt, dbody, tol=tol, fringe=fringe, follow=Follow(anchor) if follow_nest else None,
                    solver=solver, reflux=reflux, method=method, fac_cycles=fac,
                    outline=lambda xl, a, t: swimmer2d.placed(swimmer, xl, a, t).outline)
    return {"nst": nst, "layout": info, "nb": nb, "swimmer": swimmer, "measure": measure, "dt": dt,
            "steps_per_period": m, "x0": anchor, "h0": h0, "base_h": base_h, "levels": levels, "box": tuple(box),
            "solver": solver, "follow": follow_nest, "fringe": fringe, "reflux": reflux, "midline": midline,
            "measure_kind": measure_kind}


def _record(carry, info):
    return {"xc": jnp.stack(carry[2]), "q": carry[3], "alpha": carry[5], "frame": info["frame_velocity"],
            "cg": info["cg_iterations"], "residual": jnp.max(info["cg_residual"]), "extent": info["extent"],
            "clearance": info["clearance"], "momentum": info["momentum"], "umax": info["umax"],
            "shift": info["shift"], "jacobian": info["jacobian"], "mass": info["mass"],
            "source": info["net_source"][1]}


def march(run: dict, nsteps: int):
    """March ``nsteps`` from rest; returns ``(state, histories, seconds, compile_seconds)``."""
    nb = run["nb"]
    state = nb.initial_state(run["x0"])
    weights = nb.static_weights()
    t0 = time.perf_counter()
    fn = jax.jit(nb.march(nsteps, _record)).lower(state, weights).compile()
    compile_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    final, hist = jax.block_until_ready(fn(state, weights))
    seconds = time.perf_counter() - t0
    return final, {k: np.asarray(v) for k, v in hist.items()}, seconds, compile_seconds


def _state_arrays(state) -> dict:
    u, phi, xc, q, q_prev, orientation, t, k = state
    out = {"xc": np.asarray([float(c) for c in xc]), "q": np.asarray(q), "q_prev": np.asarray(q_prev),
           "orientation": np.asarray(orientation), "t": np.asarray(t), "k": np.asarray(k)}
    for l, (ul, pl) in enumerate(zip(u, phi)):
        out[f"phi_{l}"] = np.asarray(pl)
        for d, c in enumerate(ul):
            out[f"u_{l}_{d}"] = np.asarray(c)
    return out


def _state_from(arrays, levels: int, ndim: int = 2):
    u = [tuple(jnp.asarray(arrays[f"u_{l}_{d}"]) for d in range(ndim)) for l in range(levels)]
    phi = [jnp.asarray(arrays[f"phi_{l}"]) for l in range(levels)]
    return (u, phi, tuple(jnp.asarray(c) for c in arrays["xc"]), jnp.asarray(arrays["q"]), jnp.asarray(arrays["q_prev"]),
            jnp.asarray(arrays["orientation"]), jnp.asarray(arrays["t"]), jnp.asarray(arrays["k"]))


def march_chunked(run: dict, nsteps: int, chunk: int, checkpoint: str | None = None, resume: str | None = None,
                  label: str = "", deadline: float | None = None):
    """``nsteps`` steps in compiled pieces of ``chunk`` steps (``nsteps`` a multiple of ``chunk``).

    One compiled function serves every piece, so the arithmetic of a step is that of :func:`march`;
    after each piece the histories so far and the state are written to ``checkpoint`` (an ``.npz``
    file, replaced atomically), and a run whose ``resume`` file exists continues from it. If
    ``deadline`` (a ``time.perf_counter()`` value) has passed after a piece, the march stops there.
    Returns ``(state, histories, seconds, compile_seconds, steps_done, resumed_from)``; ``seconds`` adds
    the marching time of earlier jobs stored in the file.
    """
    if nsteps % chunk:
        raise ValueError(f"{nsteps} steps are not a multiple of the piece of {chunk}")
    nb = run["nb"]
    levels = run["nst"].levels
    state = nb.initial_state(run["x0"])
    hist, done, seconds, resumed = None, 0, 0.0, 0
    if resume is not None and os.path.exists(resume):
        with np.load(resume, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta["steps_total"] != nsteps or abs(meta["dt"] - run["dt"]) > 1e-15 or meta["levels"] != levels:
                raise ValueError(f"checkpoint {resume} belongs to another run: {meta}")
            state = _state_from({k: z[k] for k in z.files if not k.startswith("hist_") and k != "meta"}, levels)
            hist = {k[5:]: z[k] for k in z.files if k.startswith("hist_")}
            done, seconds = int(meta["steps_done"]), float(meta["seconds"])
        resumed = done
        print(f"B5N {label} resumed from step {done} of {nsteps} ({resume})", flush=True)
    weights = nb.static_weights()
    t0 = time.perf_counter()
    fn = jax.jit(nb.march(chunk, _record)).lower(state, weights).compile()
    compile_seconds = time.perf_counter() - t0
    while done < nsteps:
        t0 = time.perf_counter()
        state, piece = jax.block_until_ready(fn(state, weights))
        seconds += time.perf_counter() - t0
        piece = {k: np.asarray(v) for k, v in piece.items()}
        hist = piece if hist is None else {k: np.concatenate([hist[k], piece[k]]) for k in piece}
        done += chunk
        xc = hist["xc"]
        before = xc[-chunk - 1, 0] if done > chunk else run["x0"][0]
        speed = -(xc[-1, 0] - before) / (chunk * run["dt"])
        print(f"B5N {label} step {done}/{nsteps} t={done * run['dt']:.2f} speed over the piece {speed:.5f} "
              f"marching {seconds:.0f} s", flush=True)
        if checkpoint is not None:
            os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
            meta = {"steps_total": nsteps, "steps_done": done, "dt": run["dt"], "levels": levels, "seconds": seconds,
                    "label": label}
            tmp = checkpoint + ".tmp.npz"
            np.savez(tmp, meta=json.dumps(meta), **_state_arrays(state), **{f"hist_{k}": v for k, v in hist.items()})
            os.replace(tmp, checkpoint)
        if deadline is not None and done < nsteps and time.perf_counter() > deadline:
            print(f"B5N {label} stopped at step {done} of {nsteps}: the time budget of the job is used up", flush=True)
            break
    return state, hist, seconds, compile_seconds, done, resumed


def snapshot(run: dict, final, name: str) -> None:
    """The final state of every level in the frame of the swimmer (``FLUIDCRAFT_FIELDS_DIR``): the coarsest
    level as a view that starts at the damping zone, the patches with their own origins."""
    if not field_snapshots.enabled():
        return
    nst, nb = run["nst"], run["nb"]
    u, phi, xc, _, _, orientation, t, k = final
    xc = np.asarray([float(c) for c in xc])
    k = np.asarray(k)
    hb = nst.grids[-1].h
    xg = xc - k * hb                                           # the centre in grid coordinates
    xl = tuple(jnp.asarray(xg[e] - nst.origins[0][e]) for e in range(2))
    sdf = np.asarray(run["measure"](xl, jnp.asarray(orientation), jnp.asarray(t)).dist_c)
    boxes = [[[float(nst.origins[l][e] - xg[e]), float(nst.origins[l][e] + nst.grids[l].cells[e] * nst.grids[l].h - xg[e])]
              for e in range(2)] for l in range(nst.levels - 1)]
    meta = {"frame": "swimmer (x - x_c, y - y_c)", "levels": nst.levels, "boxes": boxes, "base_h": run["base_h"],
            "h0": run["h0"], "box": list(run["box"]), "fringe": None if run["fringe"] is None else run["fringe"].label(),
            "midline": run["midline"], "length_unit": "L", "time_unit": "T"}
    for l in range(nst.levels):
        grid = nst.grids[l]
        if l == nst.levels - 1:
            nx, ny = grid.shape
            ahead = 2.0
            if run["fringe"] is not None and run["fringe"].ahead[0] is not None and run["fringe"].ahead[0] < 0.0:
                ahead = -float(run["fringe"].ahead[0])
            ic, jc = int(round(xg[0] / hb)), int(round(xg[1] / hb))
            ia, jb = int(round(ahead / hb)), ny // 2
            xs = [(ic - ia + i) % nx for i in range(nx)]
            ys = [(jc - jb + i) % ny for i in range(ny)]
            view = lambda a: np.take(np.take(np.asarray(a), xs, axis=0), ys, axis=1)
            origin = ((ic - ia) * hb - xg[0], (jc - jb) * hb - xg[1])
            field_snapshots.save("B5N", f"{name}-L{l}", grid, tuple(view(c) for c in u[l]), p=view(phi[l]),
                        sdf=view(sdf) if l == 0 else None, origin=origin, time=float(t), level=l, **meta)
        else:
            origin = tuple(nst.origins[l][e] - grid.ghost[e] * grid.h - xg[e] for e in range(2))
            field_snapshots.save("B5N", f"{name}-L{l}", grid, u[l], p=phi[l], sdf=sdf if l == 0 else None, origin=origin,
                        time=float(t), level=l, **meta)


def summarize(run: dict, hist: dict, nsteps: int, seconds: float, compile_seconds: float) -> dict:
    nst, nb, dt, m, x0 = run["nst"], run["nb"], run["dt"], run["steps_per_period"], run["x0"]
    xc = hist["xc"]

    def x_at(t):
        k = int(round(t / dt))
        return x0[0] if k <= 0 else float(xc[min(k, nsteps) - 1, 0])

    speed = lambda a, b: -(x_at(b) - x_at(a)) / (b - a)
    t_fin = nsteps * dt
    n_periods = int(math.floor(t_fin + 1e-9))
    last = slice(max(0, nsteps - m), nsteps)
    stride = max(1, m // 32)
    cg = hist["cg"]                                            # (steps, 2 stages, 1 + modes)
    clearance = np.min(hist["clearance"], axis=0)
    shifts = np.abs(hist["shift"]).sum(axis=0)
    full = t_fin >= eel_uniform_2d.WINDOW[1] - 1e-9
    finite = bool(all(np.all(np.isfinite(v)) for k, v in hist.items() if k != "clearance"))
    cost = {str(d): c for d, c in nb.shift.cost.items()} if nb.shift is not None else None
    jac, mass = hist["jacobian"], hist["mass"]
    row = {
        "base_h": run["base_h"], "refinements": run["levels"], "levels": nst.levels, "h_near": run["h0"],
        "box": list(run["box"]), "midline": run["midline"], "solver": run["solver"], "follow": run["follow"],
        "reflux": run["reflux"], "measure": run["measure_kind"], "method": run["nb"].method, "tol": run["nb"].tol,
        "fac_cycles": run["nb"].fac_cycles,
        "fringe": None if run["fringe"] is None else {"label": run["fringe"].label(), "ahead": list(run["fringe"].ahead),
                                                      "width": list(run["fringe"].width), "tau": run["fringe"].tau},
        "layout": run["layout"], "cells_composite": nst.cells(), "cells_stored": nst.stored(),
        "cells_uniform_at_h_near": run["layout"]["cells_uniform_at_finest"],
        "dt": dt, "steps": nsteps, "steps_per_period": m, "t_end": t_fin, "x0": list(x0),
        "midline_points": int(run["swimmer"].s.size), "finite": finite,
        "umax_max": float(np.max(hist["umax"])),
        "iterations_pressure_mean": float(np.mean(cg[:, :, 0])), "iterations_pressure_max": int(np.max(cg[:, :, 0])),
        "iterations_influence_mean": float(np.mean(cg[:, :, 1:])), "iterations_influence_max": int(np.max(cg[:, :, 1:])),
        "iterations_per_step_mean": float(np.mean(np.sum(cg, axis=(1, 2)))),
        "solves_per_step": int(cg.shape[1] * cg.shape[2]),
        "residual_max": float(np.max(hist["residual"])), "net_source_abs_max": float(np.max(np.abs(hist["source"]))),
        "extent_max": float(np.max(hist["extent"])),
        "clearance_min": [float(c) if np.isfinite(c) else None for c in clearance],
        "clearance_min_cells": [float(c / g.h) if np.isfinite(c) else None for c, g in zip(clearance, nst.grids)],
        "shifts": [int(v) for v in shifts], "shifts_per_period": [float(v / t_fin) for v in shifts],
        "steps_per_shift_x": float(nsteps / shifts[0]) if shifts[0] else None, "shift_cost": cost,
        "speed_periods": [speed(k, k + 1) for k in range(n_periods)],
        "mean_forward_speed_8_11.5": speed(*eel_uniform_2d.WINDOW) if full else None,
        "mean_forward_speed_9.5_11.5": speed(9.5, 11.5) if full else None,
        "mean_forward_speed_last_period": speed(n_periods - 1, n_periods) if n_periods else None,
        "lateral_drift": float(xc[-1, 1] - x0[1]),
        "yaw_half_range_last_period_deg": float(0.5 * np.degrees(np.ptp(hist["alpha"][last]))),
        "yaw_mean_last_period_deg": float(np.degrees(np.mean(hist["alpha"][last]))),
        "momentum_abs_max": float(np.max(np.abs(hist["momentum"]))),
        "jacobian_last": jac[-1].tolist(), "mass_last": mass[-1].tolist(),
        "seconds": seconds, "compile_seconds": compile_seconds, "ms_per_step": 1e3 * seconds / nsteps,
        "ns_per_composite_cell_step": 1e9 * seconds / (nst.cells() * nsteps),
        "layer": "JAX reference layer (float64), not the CUDA target",
        "history": {"t": (dt * np.arange(1, nsteps + 1))[stride - 1::stride].tolist(),
                    "u_forward": (-hist["frame"][stride - 1::stride, 0]).tolist(),
                    "u_lateral": hist["frame"][stride - 1::stride, 1].tolist(),
                    "yaw_deg": np.degrees(hist["alpha"][stride - 1::stride]).tolist(),
                    "xc": xc[stride - 1::stride].tolist(),
                    "clearance": np.where(np.isfinite(hist["clearance"]), hist["clearance"], -1.0)[stride - 1::stride].tolist(),
                    "iterations": np.sum(cg, axis=(1, 2))[stride - 1::stride].tolist()},
    }
    return row


def swim(base_h: float, levels: int, t_end: float, name: str | None = None, pieces: bool = False,
         deadline: float | None = None, **options) -> dict:
    """One swim and its summary. ``pieces=True`` marches in pieces of half a period with a checkpoint after
    each (``$FLUIDCRAFT_EEL_2D_CKPT/<name>.npz``; a file of that name in ``$FLUIDCRAFT_EEL_2D_RESUME`` is continued), for
    runs that may not fit into one job; an unfinished run returns ``complete: False``."""
    run = make_run(base_h, levels, **options)
    nsteps = int(round(t_end / run["dt"]))
    chunk = run["steps_per_period"] // 2
    in_pieces = pieces and nsteps % chunk == 0
    if in_pieces:
        ckpt_dir, resume_dir = os.environ.get("FLUIDCRAFT_EEL_2D_CKPT"), os.environ.get("FLUIDCRAFT_EEL_2D_RESUME")
        final, hist, seconds, compile_seconds, done, resumed = march_chunked(
            run, nsteps, chunk, checkpoint=None if not (ckpt_dir and name) else os.path.join(ckpt_dir, name + ".npz"),
            resume=None if not (resume_dir and name) else os.path.join(resume_dir, name + ".npz"), label=name or "",
            deadline=deadline)
    else:
        final, hist, seconds, compile_seconds = march(run, nsteps)
        done, resumed = nsteps, 0
    row = summarize(run, hist, done, seconds, compile_seconds)
    row.update({"complete": done == nsteps, "steps_target": nsteps, "resumed_from_step": resumed,
                "marched_in_pieces_of": chunk if in_pieces else None})
    # residual divergence of the final state (its spread over the fluid cells), times h_near, in L/T
    try:
        row["divergence_spread_h"] = float(run["nb"].divergence_spread(final)) * run["h0"]
    except Exception as err:                 # a diagnostic must not lose the run
        row["divergence_spread_h"] = None
        row["divergence_error"] = f"{type(err).__name__}: {err}"[:300]
    if name is not None and done == nsteps:
        try:
            snapshot(run, final, name)
        except Exception as err:
            row["snapshot_error"] = f"{type(err).__name__}: {err}"[:300]
    return row


# --------------------------------------------------------------------------- the swims

def _spec(spec: str):
    head, *opts = spec.split("/")
    parts = head.split(":")
    base_h, levels = float(parts[0]), int(parts[1])
    t_end = float(parts[2]) if len(parts) > 2 else eel_uniform_2d.T_END
    kv = dict(o.split("=") for o in opts)
    options = {}
    if "pad" in kv:
        options["pad"] = float(kv["pad"])
    if "behind" in kv:
        options["behind"] = float(kv["behind"])
    if "reflux" in kv:
        options["reflux"] = bool(int(kv["reflux"]))
    if "solver" in kv:
        options["solver"] = kv["solver"]
    if "follow" in kv:
        options["follow_nest"] = bool(int(kv["follow"]))
    if "mid" in kv:
        options["midline"] = kv["mid"]
    if "measure" in kv:
        options["measure_kind"] = kv["measure"]
    if "method" in kv:
        options["method"] = kv["method"]
    if "fac" in kv:
        options["fac"] = kv["fac"]
    if "tol" in kv:
        options["tol"] = float(kv["tol"])
    if "pieces" in kv:
        options["pieces"] = bool(int(kv["pieces"]))
    if "box" in kv:
        options["box"] = tuple(float(v) for v in kv["box"].split("x"))
    name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in spec)
    return base_h, levels, t_end, options, name


def _near_body_cells(runs) -> list[float]:
    """L/h near the body of each run (``base_h:levels[...]``: the finest spacing is base_h / 2^levels)."""
    return [2 ** int(r.split("/")[0].split(":")[1]) / float(r.split(":")[0]) for r in runs]


# The knobs of the swims (fluidcraft.harness.knobs), with the environment variables the case always read. The catalogue
# has swims at near-body spacings 0.005, 0.0025 and 0.00125 L (L/h 200 to 800 near the body).
KNOBS = {"run": [
    Knob("runs", "strs", default=("0.02:0", "0.02:1"), quick=("0.04:1:0.5",), env="FLUIDCRAFT_EEL_2D_RUNS",
         role="resolution", recorded_range=(200, 800), judged_min=200, measure=_near_body_cells,
         doc="base_h:levels[:t_end][/key=value ...] per swim"),
    Knob("budget", "float", default=1e9, env="FLUIDCRAFT_EEL_2D_BUDGET", role="run",
         doc="seconds; swims not started by then are skipped"),
    Knob("ckpt", "str", default=None, optional=True, env="FLUIDCRAFT_EEL_2D_CKPT", env_only=True, role="io",
         doc="checkpoint folder"),
    Knob("resume", "str", default=None, optional=True, env="FLUIDCRAFT_EEL_2D_RESUME", env_only=True, role="io",
         doc="folder of checkpoints to continue"),
]}


def run_swims(quick: bool = False, out: str | None = None, spec: dict | None = None) -> dict:
    """``spec``: values of ``KNOBS["run"]`` (``None``: the environment variables or the defaults, as before)."""
    if spec is None:
        text = os.environ.get("FLUIDCRAFT_EEL_2D_RUNS", "0.04:1:0.5" if quick else "0.02:0 0.02:1")
        budget = float(os.environ.get("FLUIDCRAFT_EEL_2D_BUDGET", "1e9"))
        specs = text.split()
    else:
        k = knobs.values(KNOBS["run"], spec, quick)
        specs, budget = list(k["runs"]), k["budget"]
    start = time.perf_counter()
    rows, failed, skipped = [], [], []
    for spec in specs:
        if time.perf_counter() - start > budget:
            skipped.append(spec)
            continue
        base_h, levels, t_end, options, name = _spec(spec)
        try:
            row = swim(base_h, levels, t_end, name=name, deadline=start + budget, **options)
        except Exception as err:                 # one failed run must not lose the others
            failed.append({"spec": spec, "error": f"{type(err).__name__}: {err}"[:800]})
            print(f"B5N {spec} FAILED: {failed[-1]['error']}", flush=True)
            continue
        row["spec"] = spec
        rows.append(row)
        if not row["complete"]:
            print(f"B5N {spec} incomplete: {row['steps']} of {row['steps_target']} steps, checkpoint kept", flush=True)
        print(f"B5N {spec} h_near={row['h_near']:g} cells={row['cells_composite']} "
              f"u[8,11.5]={row['mean_forward_speed_8_11.5']} last={row['mean_forward_speed_last_period']} "
              f"it/step={row['iterations_per_step_mean']:.1f} clearance_cells={row['clearance_min_cells']} "
              f"shifts={row['shifts']} ms/step={row['ms_per_step']:.1f} compile={row['compile_seconds']:.0f}s",
              flush=True)
        if out:
            with open(out + ".partial", "w") as fh:
                json.dump({"case": "B5N", "rows": rows, "failed": failed}, fh, indent=1, default=float)
    checks = {"finite": all(r["finite"] for r in rows), "none_failed": not failed,
              "iterations_below_maxiter": all(max(r["iterations_pressure_max"], r["iterations_influence_max"])
                                              < (500 if r["solver"] == "uniform" else 100) for r in rows),
              "outline_inside_finest_box": all(r["refinements"] == 0 or r["clearance_min_cells"][0] >= CLEARANCE_CELLS
                                               for r in rows)}
    return {"case": "B5N", "host": socket.gethostname(), "rows": rows, "failed": failed, "skipped": skipped,
            "device_uniform_reference": {str(k): v for k, v in DEVICE_UNIFORM.items()},
            "reference": {"kern2006": eel_uniform_2d.REFERENCE["kern2006"], "gazzola2011": eel_uniform_2d.REFERENCE["sigma"]},
            "checks": checks, "passed": all(checks.values())}


CASES = {"run": run_swims}

