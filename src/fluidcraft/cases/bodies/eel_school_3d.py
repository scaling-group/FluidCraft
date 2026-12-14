"""C6b: several self-propelled swimmers on the 3D core's ``Swim`` (:class:`fluidcraft.cuda.swim3d.Swim3D` with
``bodies > 1``); the judge is :func:`fluidcraft.ref.school3d.make_school_step`.

Cases (``python -m fluidcraft.cases.bodies.eel_school_3d CASE --out file.json``):

* ``tandem_pair``: the tandem pair against one fish (speed, power, cost of transport).

The work of each body per step against the reference is the solver check ``tests/checks/eel_school_3d_work.py``.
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

from fluidcraft.cuda import swim3d
from fluidcraft.ref import school3d
from fluidcraft.ref.free_body import DeformingBody
from fluidcraft.cases.bodies import eel_reference_3d
from fluidcraft.cases.common import eel_setup_3d
from fluidcraft.cases.common import convection_scheme as _conv

NU, WEAK = eel_setup_3d.NU, eel_setup_3d.WEAK
BOX = (4.0, 2.0, 1.0)
def _spread(xcs):
    a = np.asarray(xcs, dtype=np.float64)
    return tuple(float(v) for v in a.max(axis=0) - a.min(axis=0))


def make_solver(s, xcs, dofs, influence, tol, dtype, nsteps, t0, fringe=None, host=False, phases=None,
                window=None, drift=0.25, power=False, fringe_body=None):
    return swim3d.Swim3D(s["grid"], s["sw"], s["measure"], NU, s["dt"], nsteps, dofs=dofs, influence=influence,
                         weak_link=WEAK, tol=tol, t0=t0, mg_dtype=dtype, fringe=fringe, bodies=len(xcs),
                         phases=phases, spread=_spread(xcs), host=host, window=window, drift=drift, power=power,
                         fringe_body=fringe_body)


def reference_steps(s, nb, dofs, influence, tol, xcs, yaws, t0, nsteps, fringe=None, power=False, fringe_body=None):
    """The reference step (:func:`fluidcraft.ref.school3d.make_school_step`), step by step, the bodies in phase."""
    grid = s["grid"]
    policy = eel_reference_3d.INFLUENCE_POLICIES[influence]
    phases = [0.0] * nb
    bodies = [DeformingBody(school3d.shifted(s["measure"], ph), 1.0, (0.0,) * dofs, sigma=True, weak_link=WEAK)
              for ph in phases]
    step = school3d.make_school_step(grid, NU, s["dt"], bodies, tol=tol, maxiter=500, diagnostics=True,
                                   influence=policy, power=power)
    if fringe is not None:
        step = school3d.school_fringe(step, grid, fringe, s["dt"], body=fringe_body)
    step = jax.jit(step)
    zeros = jnp.zeros(grid.shape)
    m = nb * dofs
    state = ((zeros, zeros, zeros), zeros, tuple(tuple(jnp.asarray(float(c)) for c in xc) for xc in xcs),
             jnp.zeros(m), jnp.zeros(m), tuple(jnp.asarray(float(y)) for y in yaws), jnp.asarray(float(t0)))
    if policy is not None:
        state = state + (school3d.initial_extra(grid, m),)
    for _ in range(nsteps):
        prev = state
        state, info = step(state)
        u, phi = eel_setup_3d._np_state(state[0], state[1])
        yield {"u": u, "phi": phi, "xc": np.asarray([[float(c) for c in xc] for xc in state[2]]),
               "q": np.asarray(state[3]), "yaw": np.asarray([float(y) for y in state[5]]),
               "cg": np.asarray(info["cg_iterations"]), "residual": np.asarray(info["cg_residual"]),
               "imbalance": np.asarray(info["net_source"]), "momentum": np.asarray(info["momentum"]),
               "frame": np.asarray(info["frame_velocity"]), "correction": np.asarray(info["correction"][0]),
               "start": ([[float(c) for c in xc] for xc in prev[2]], [float(y) for y in prev[5]], float(prev[6]),
                         np.asarray(prev[3])), "work": np.asarray(info["work"]) if power else None}


def _env(name, default):
    return os.environ.get(name, default).split()


ARRANGEMENTS = {
    "single": ((4.0, 2.0, 1.0), [(0.0, 0.0, 0.0)]),
    "single_y3": ((4.0, 3.0, 1.0), [(0.0, 0.0, 0.0)]),
    "far_pair": ((4.0, 6.0, 1.0), [(0.0, -1.5, 0.0), (0.0, 1.5, 0.0)]),
    "side2": ((4.0, 2.5, 1.0), [(0.0, -0.2, 0.0), (0.0, 0.2, 0.0)]),
    "side3": ((4.0, 3.0, 1.0), [(0.0, -0.4, 0.0), (0.0, 0.0, 0.0), (0.0, 0.4, 0.0)]),
    "tandem2": ((5.5, 2.0, 1.0), [(-0.75, 0.0, 0.0), (0.75, 0.0, 0.0)]),
    "tandem3": ((7.0, 2.0, 1.0), [(-1.5, 0.0, 0.0), (0.0, 0.0, 0.0), (1.5, 0.0, 0.0)]),
    # a window 4 L wide in y (damping zones on both open sides, following the leader)
    # (6 L along x: with 4 L in y the multigrid coarsens x further, and 5.5 L = 11 * 2^k cells has an odd coarse level)
    "tandem2_y4": ((6.0, 4.0, 1.0), [(-0.75, 0.0, 0.0), (0.75, 0.0, 0.0)]),
    "single_y4": ((6.0, 4.0, 1.0), [(-0.75, 0.0, 0.0)]),
}


def school_sdf(s, xcs, yaws, t):
    """The combined signed distance at the cell centres of the union of the bodies' windows (for pictures; the
    reference's evaluation, k4m.body_sdf) and its first cell."""
    from fluidcraft.cases.bodies import eel_movie_3d

    parts = [eel_movie_3d.body_sdf(s, xc, y, t) for xc, y in zip(xcs, yaws)]
    lo = [min(p[1][e] for p in parts) for e in range(3)]
    hi = [max(p[1][e] + p[0].shape[e] for p in parts) for e in range(3)]
    out = np.full([b - a for a, b in zip(lo, hi)], 1.0e3, dtype=np.float32)
    for sd, st in parts:
        sl = tuple(slice(st[e] - lo[e], st[e] - lo[e] + sd.shape[e]) for e in range(3))
        out[sl] = np.minimum(out[sl], sd)
    return out, lo


def school_swim(arrangement: str, gait: str, res: int, t_end: float, frames_every: float = 0.0,
                name: str | None = None, phases=None, frames_from: float = 0.0, follow_body: int | None = None,
                ay: float | None = None, vorticity: bool = False) -> dict:
    """A swim of the fish of ``arrangement`` from rest, in phase, yaw 0, on the device (4 degrees of freedom per
    fish, R2 influence reuse ``reuse``, tolerance 1e-6, an fp32 V-cycle, drift 0.5); the following window has
    one damping zone across x, ``-ax`` = 1.5 ahead of the leading fish (k4's ``ax=-1.5``, width 0.5, tau 0.1). Speeds are
    the mean forward speeds over the last two periods, per fish. With ``FLUIDCRAFT_FIELDS_DIR`` and ``frames_every`` >
    0: frame files of ``examples/showcases/fish/render_swim.py`` in ``<dir>/frames/<name>/`` every so many periods, centred on the
    group. ``phases``: the time offsets of the bodies' kinematics (``Swim3D``'s; a negative offset makes that body
    start its ramp later, so ``[0, -0.5]`` is a follower half a period behind); ``frames_from``: the first frame time.
    ``follow_body``: the window (zones and pictures) follows that body's centre instead of the group's, the x zone
    ``-ax`` ahead of it; ``ay``: a damping zone across y too (width ``wy`` = 0.5), its middle ``ay`` from the window's
    centre.
    ``vorticity``: the frames also hold all vorticity components and its magnitude (``frames.save_frame``).
    """
    from fluidcraft.ref.fringe import Fringe
    from fluidcraft.cases.common import field_snapshots, field_frames_3d
    from fluidcraft.cases.bodies import eel_movie_3d

    ax, influence, tol, mg_dtype, dofs, drift, wy = -1.5, "reuse", 1e-6, np.float32, 4, 0.5, 0.5
    box, rel = ARRANGEMENTS[arrangement]
    s = eel_setup_3d.setup(gait, res, box)
    m_per, dt = s["steps_per_period"], s["dt"]
    nsteps = int(round(t_end / dt))
    mid = [0.5 * b for b in box]
    xcs = [[mid[e] + r[e] for e in range(3)] for r in rel]
    nb = len(xcs)
    xs = [x[0] for x in xcs]
    lead = min(xs) - 0.5 * (min(xs) + max(xs))
    if follow_body is not None:
        lead = 0.0
    fringe = Fringe(ahead=(lead + ax, ay, None), width=(0.5, wy if ay is not None else None, None), tau=0.1)
    t0 = time.perf_counter()
    st = swim3d.Swim3D(s["grid"], s["sw"], s["measure"], NU, dt, nsteps, dofs=dofs, influence=influence,
                       weak_link=WEAK, tol=tol, mg_dtype=mg_dtype, fringe=fringe, bodies=nb, spread=_spread(xcs),
                       drift=drift, power=True, phases=phases, fringe_body=follow_body if nb > 1 else None)
    setup_seconds = time.perf_counter() - t0
    if nb > 1:
        st.set_state(xc=xcs, yaw=[0.0] * nb, step=0)
    else:
        st.set_state(xc=xcs[0], yaw=0.0, step=0)
    name = name or f"{arrangement}-{gait.lower()}-res{res}"
    fdir = None
    if frames_every > 0.0 and field_snapshots.enabled():
        fdir = os.path.join(os.environ[field_snapshots.ENV], "frames", name)
        os.makedirs(fdir, exist_ok=True)
    every = int(round(frames_every * m_per)) if fdir else nsteps
    first = int(round(frames_from / dt)) if fdir else 0
    view = ((lead + ax, lead + ax + box[0]), (-0.5 * box[1], 0.5 * box[1]), (-0.5, 0.5))
    done, nframe, frame_seconds = 0, 0, 0.0
    t_run = time.perf_counter()
    while done < nsteps:
        n = min(every, nsteps - done) if done >= first else min(first, nsteps) - done
        st.advance(n)
        done += n
        if fdir and done >= first:
            tf = time.perf_counter()
            b = st.body_state()
            bx = np.atleast_2d(b["xc"])
            by = np.atleast_1d(b["yaw"])
            gc = 0.5 * (bx.min(axis=0) + bx.max(axis=0)) if follow_body is None else bx[follow_body]
            sdf, sdf_start = school_sdf(s, bx, by, b["t"])
            u = st.state()["u"]
            field_frames_3d.save_frame(os.path.join(fdir, f"frame_{nframe:05d}.npz"), u, "ref", s["h"], gc, view, b["t"],
                              sdf=sdf, sdf_start=sdf_start, gait=gait, res=res, box=list(box), length=eel_setup_3d.LENGTH,
                              period=eel_setup_3d.PERIOD, nu=NU, step=int(done), yaw=float(by[0]), bodies=nb,
                              arrangement=arrangement, boundary="following window", zones=eel_movie_3d.zones(fringe),
                              fringe=fringe.label(), vorticity=vorticity,
                              title=f"{nb} fish {gait}, {arrangement}" + (", frame follows the leader"
                                                                          if follow_body == 0 else ""))
            nframe += 1
            frame_seconds += time.perf_counter() - tf
            print(f"{name} step={done}/{nsteps} t={b['t']:.3f} wall={time.perf_counter() - t_run:.0f}s", flush=True)
    seconds = time.perf_counter() - t_run
    hist = st.history(nsteps)
    xc = hist["xc"] if nb > 1 else hist["xc"][:, None, :]
    yaw = hist["yaw"] if nb > 1 else hist["yaw"][:, None]
    x_start = np.asarray(xcs)[:, 0]

    def x_at(k):
        return x_start if k <= 0 else xc[min(k, nsteps) - 1, :, 0]

    def speed(ta, tb):
        return (-(x_at(int(round(tb / dt))) - x_at(int(round(ta / dt)))) / (tb - ta)).tolist()

    n_periods = int(math.floor(nsteps * dt + 1e-9))
    t_fin = nsteps * dt
    w0 = max(0.0, t_fin - 2.0)
    stride = max(1, m_per // 16)
    frame = hist["frame"]
    last = slice(max(0, nsteps - m_per), nsteps)
    work = hist["work"]
    wsl = slice(int(round(w0 / dt)), nsteps)
    mean_power = (np.mean(work[wsl], axis=0) / dt).tolist()
    out = {"arrangement": arrangement, "gait": gait, "res": res, "box": list(box), "cells": list(s["grid"].shape),
           "phases": [0.0] * nb if phases is None else [float(v) for v in phases],
           "follow_body": follow_body,
           "bodies": nb, "x0": xcs, "dt": dt, "steps": nsteps, "steps_per_period": m_per, "t_end": t_fin,
           "fringe": fringe.label(), "fringe_ahead_of_centre": fringe.ahead[0], "window": list(st.window),
           "dofs": dofs, "influence": influence, "tol": tol, "cycle": np.dtype(mg_dtype).name,
           "finite": bool(all(np.all(np.isfinite(v)) for v in hist.values())),
           "speed_periods": [speed(k, k + 1) for k in range(n_periods)], "speed_window": [w0, t_fin],
           "mean_forward_speed": speed(w0, t_fin),
           "mean_power": mean_power,
           "cost_of_transport": [p / u if u != 0.0 else None for p, u in zip(mean_power, speed(w0, t_fin))],
           "lateral_drift": (xc[-1, :, 1] - np.asarray(xcs)[:, 1]).tolist(),
           "streamwise_offset_end": (xc[-1, :, 0] - xc[-1, 0, 0]).tolist(),
           "yaw_mean_last_period_deg": np.degrees(np.mean(yaw[last], axis=0)).tolist(),
           "yaw_half_range_last_period_deg": (0.5 * np.degrees(np.ptp(yaw[last], axis=0))).tolist(),
           "lateral_speed_mean_last_period": [float(np.mean(frame[last, b * dofs + 1])) for b in range(nb)],
           "cg_mean": float(np.mean(hist["cg"])), "cg_max": int(np.max(hist["cg"])),
           "contact_points": float(np.sum(hist["contact"])) if nb > 1 else 0.0,
           "seconds": seconds, "frame_seconds": frame_seconds, "setup_seconds": setup_seconds,
           "ms_per_step": 1e3 * (seconds - frame_seconds) / nsteps,
           "history": {"t": hist["t"][stride - 1::stride].tolist(), "xc": xc[stride - 1::stride].tolist(),
                       "yaw": yaw[stride - 1::stride].tolist(),
                       "u_forward": (-frame[stride - 1::stride][:, [b * dofs for b in range(nb)]]).tolist(),
                       "power": (work[stride - 1::stride] / dt).tolist()},
           "frames": nframe, "name": name, "field_sha256": eel_setup_3d._hash(st.state()["u"])}
    speeds = " ".join(f"{v:.5f}" for v in out["mean_forward_speed"])
    print(f"{name}: speeds {speeds} drift {out['lateral_drift']} ms/step {out['ms_per_step']:.1f}", flush=True)
    return out


def _parse_pair_run(text: str):
    """``arrangement[:phase,phase,...]`` (``+`` may stand for spaces between runs, ``/`` for ``,``: scheduler variable
lists)."""
    name, _, ph = text.partition(":")
    return name, None if not ph else [float(v) for v in ph.replace("/", ",").split(",")]


def run_pairs(quick: bool = False) -> dict:
    """The tandem pair (report only): the runs of ``FLUIDCRAFT_EEL_SCHOOL_RUNS``
    (``arrangement[:phases]``) at ``FLUIDCRAFT_EEL_SCHOOL_RES`` to ``FLUIDCRAFT_EEL_SCHOOL_TEND``; frames from ``FLUIDCRAFT_EEL_SCHOOL_FRAMES_FROM`` every
    ``FLUIDCRAFT_EEL_SCHOOL_FRAMES`` periods. Each fish's speed, power and cost of transport against the run named ``single`` of
    the same list (same box type, following window and grid)."""
    res = int(os.environ.get("FLUIDCRAFT_EEL_SCHOOL_RES", 32 if quick else 128))
    t_end = float(os.environ.get("FLUIDCRAFT_EEL_SCHOOL_TEND", 1.0 if quick else 20.0))
    gait = os.environ.get("FLUIDCRAFT_EEL_SCHOOL_GAIT", "kern_fast")
    every = float(os.environ.get("FLUIDCRAFT_EEL_SCHOOL_FRAMES", 0.0))
    first = float(os.environ.get("FLUIDCRAFT_EEL_SCHOOL_FRAMES_FROM", 0.0))
    follow_body = os.environ.get("FLUIDCRAFT_EEL_SCHOOL_FOLLOW")           # a body index: the window follows that body
    follow_body = None if follow_body in (None, "") else int(follow_body)
    ay = os.environ.get("FLUIDCRAFT_EEL_SCHOOL_AY")                         # the y zone's middle from the window's centre
    ay = None if ay in (None, "") else float(ay)
    vorticity = os.environ.get("FLUIDCRAFT_EEL_SCHOOL_VORTICITY", "0") == "1"   # frames with every vorticity component
    specs = [_parse_pair_run(v) for v in os.environ.get("FLUIDCRAFT_EEL_SCHOOL_RUNS", "single tandem2").replace("+", " ").split()]
    runs = []
    for arrangement, phases in specs:
        tag = "" if phases is None else "_ph" + "_".join(f"{v:g}" for v in phases)
        runs.append(school_swim(arrangement, gait, res, t_end, frames_every=every, frames_from=first, phases=phases,
                                name=f"{arrangement}{tag}-{gait.lower()}-res{res}", follow_body=follow_body, ay=ay,
                                vorticity=vorticity))
    ref = next((r for r in runs if r["arrangement"] == "single"), None)
    table = []
    for r in runs:
        row = {"name": r["name"], "arrangement": r["arrangement"], "phases": r["phases"], "speeds": r["mean_forward_speed"],
               "power": r["mean_power"], "cost_of_transport": r["cost_of_transport"],
               "lateral_drift": r["lateral_drift"], "streamwise_offset_end": r["streamwise_offset_end"],
               "last_period_speeds": r["speed_periods"][-1] if r["speed_periods"] else None}
        if ref is not None:
            u0, p0, c0 = ref["mean_forward_speed"][0], ref["mean_power"][0], ref["cost_of_transport"][0]
            row.update(speed_change_vs_single=[(v - u0) / u0 for v in r["mean_forward_speed"]],
                       power_change_vs_single=[(v - p0) / p0 for v in r["mean_power"]],
                       cot_change_vs_single=[(v - c0) / c0 for v in r["cost_of_transport"]])
        table.append(row)
        print("MBP", row, flush=True)
    checks = {"all_finite": all(r["finite"] for r in runs), "no_contact": all(r["contact_points"] == 0.0 for r in runs),
              "cg_below_maxiter": all(r["cg_max"] < 500 for r in runs)}
    return {"case": "MBP", "host": socket.gethostname(), "res": res, "t_end": t_end, "runs": runs, "table": table,
            "checks": checks, "passed": all(checks.values())}


CASES = {"tandem_pair": run_pairs}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="fluidcraft.cases.bodies.eel_school_3d")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--out", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    print(f"{args.case} passed={report['passed']} checks={report['checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
