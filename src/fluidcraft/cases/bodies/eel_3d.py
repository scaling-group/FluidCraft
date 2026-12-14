"""Self-propelled swims of the 3D eel on the core's ``Swim`` module.

The physics runs of the fish showcase: the ``carling`` and ``kern_fast`` gaits from rest on :class:`fluidcraft.cuda.swim3d.Swim3D` (the canonical
path for new physics runs), with the settings of the K4V runs (four degrees of freedom, a following window, the
default midline).

Cases (``python -m fluidcraft.cases.bodies.eel_3d CASE --out file.json``):

* ``run``: the runs of ``FLUIDCRAFT_EEL_3D_RUNS`` (``gait:res:box:t_end[:cycle[:influence[:tol]]][/key=value ...]`` as
  ``k4._parse_run``; ``+`` may stand for spaces between runs). Each run checkpoints into
  ``FLUIDCRAFT_EEL_3D_CKPT/<name>/state.npz`` every ``FLUIDCRAFT_EEL_3D_EVERY`` periods (default 2) and at the end, and resumes
  from it; after ``FLUIDCRAFT_EEL_3D_BUDGET`` seconds a run stops at its next checkpoint (``complete`` false) and the
  runs not started are listed. With ``FLUIDCRAFT_EEL_3D_FRAMES`` = n > 0 the last n periods write ``FLUIDCRAFT_EEL_3D_FPP``
  frames per period (``fluidcraft.cases.bodies.eel_movie_3d`` frame files, for ``examples/showcases/fish/render_swim.py``) into
  ``<folder of --out>/frames/<name>/``, inside ``FLUIDCRAFT_EEL_3D_VIEW`` (``x0:x1,y0:y1,z0:z1`` in body lengths about the
  body centre, ``/`` allowed in place of ``,``; default:
  the following window's box); the final state always leaves one frame. A run holds ``<checkpoint>.lock`` while it
  runs (:class:`CheckpointLock`): a segment of the same run in another job waits for it (``FLUIDCRAFT_EEL_3D_LOCK_WAIT``
  seconds, default 7200), so that one checkpoint never has two writers.

The summary of a run has the keys of ``k4.device_swim`` that the Swim records allow (speed per period, the mean
forward speed over the last two periods, iterations, yaw, lateral speed, extent against the window's reach).
"""

from __future__ import annotations

import json
import math
import os
import socket
import time

import jax
import numpy as np

from fluidcraft.cuda import swim3d
from fluidcraft.ref import ops
from fluidcraft.cases.common import convection_scheme as _conv
from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.cases.common import eel_setup_3d
from fluidcraft.cases.bodies import eel_movie_3d


def _hash(arrays) -> str:
    return eel_setup_3d._hash(arrays)


def run_name(r: dict) -> str:
    return "swim_" + eel_setup_3d.run_name(r)


def swim(r: dict, checkpoint: str | None = None, every: int = 2, deadline: float | None = None,
         frames_dir: str | None = None, frame_periods: int = 0, fpp: int = 24, view=None) -> dict:
    """The run ``r`` (``k4._parse_run``) on ``Swim3D``; see the module text."""
    gait, res, box = r["gait"], r["res"], r["box"]
    extra = r["extra"]
    midline = eel_setup_3d.midline_name(gait, extra["midline"])
    s = eel_setup_3d.setup(gait, res, box, w_t=extra["w_t"], eps_cells=extra["eps_cells"], midline=midline)
    m, dt = s["steps_per_period"], s["dt"]
    nsteps = int(round(r["t_end"] / dt))
    nu = eel_setup_3d.NU if extra["nu"] is None else float(extra["nu"])
    fringe = extra["fringe"]
    conv = ops.convection_name(r["conv"])
    t0 = time.perf_counter()
    st = swim3d.Swim3D(s["grid"], s["sw"], s["measure"], nu, dt, nsteps, eps_cells=extra["eps_cells"], dofs=4,
                       influence=r["influence"], weak_link=eel_setup_3d.WEAK, tol=r["tol"],
                       mg_dtype=np.dtype(r["cycle"]).type, fringe=fringe, convection=conv, hist_cap=m)
    setup_seconds = time.perf_counter() - t0
    x0 = [0.5 * b for b in box]
    ck = None if checkpoint is None else os.path.join(checkpoint, "state.npz")
    start, prior = 0, None
    if ck is not None and os.path.exists(ck):
        z = np.load(ck)
        start, prior = int(z["step"]), np.asarray(z["rows"])
        st.set_state(u=(z["u0"], z["u1"], z["u2"]), phi=z["phi"], xc=[np.asarray(z["xc"])], yaw=[float(z["yaw"])],
                     q=z["q"], q_prev=z["q_prev"], step=start)
        print(f"SWV {r['spec']} resumed from {ck} at step {start}/{nsteps}", flush=True)
    else:
        st.set_state(xc=[x0], yaw=[0.0], step=0)
    print(f"SWV {r['spec']} host={socket.gethostname()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
          flush=True)

    def rows_now(done):
        new = st.history_rows(done - start)
        return new if prior is None else np.concatenate([prior, new])

    io = {"checkpoint": 0.0}

    def save_checkpoint(done):
        tc = time.perf_counter()
        fin = st.state()
        os.makedirs(checkpoint, exist_ok=True)
        tmp = os.path.join(checkpoint, "state.tmp.npz")
        np.savez(tmp, u0=fin["u"][0], u1=fin["u"][1], u2=fin["u"][2], phi=fin["phi"], xc=fin["xc"],
                 yaw=fin["yaw"], q=fin["q"], q_prev=fin["q_prev"], step=fin["step"], rows=rows_now(done))
        os.replace(tmp, ck)
        io["checkpoint"] += time.perf_counter() - tc

    if frames_dir is not None:
        fpp = next(k for k in range(min(fpp, m), m + 1) if m % k == 0)      # frames at equal intervals of time
        fview = view if view is not None else eel_movie_3d.window_view(fringe, box, eel_movie_3d.parse_view(eel_movie_3d.VIEW))
        first_frame = max(0, nsteps - frame_periods * m)
        frame_steps = sorted({k for k in range(first_frame, nsteps + 1, m // fpp) if frame_periods > 0} | {nsteps})
        os.makedirs(frames_dir, exist_ok=True)
        src = eel_movie_3d._source()
    else:
        frame_steps = []
    stops = sorted({k for k in range(start + m, nsteps, m)} | {nsteps} | {k for k in frame_steps if k > start})
    done, stopped, frame_seconds = start, False, 0.0
    frame_files = [] if frames_dir is None or start == 0 else sorted(
        f for f in os.listdir(frames_dir) if f.startswith("frame_") and f.endswith(".npz"))
    tstart = time.perf_counter()
    for mark in stops:
        if stopped:
            break
        if mark > done:
            st.advance(mark - done)
            done = mark
        b = st.body_state()                      # waits for the device
        if done % m == 0:
            print(f"SWV {r['spec']} step={done}/{nsteps} t={b['t']:.4f} x={b['xc'][0]:.6f} "
                  f"wall={time.perf_counter() - tstart:.1f}s", flush=True)
        if done in frame_steps:
            tf = time.perf_counter()
            n = len(frame_files)
            u = tuple(np.asarray(st.s.get_f64(f"u{d}", int(np.prod(st.shape)))).reshape(st.shape) for d in range(3))
            path = os.path.join(frames_dir, f"frame_{n:05d}.npz")
            eel_movie_3d.write_frame(path, s, u, "ref", b["xc"], b["yaw"], b["t"], b["step"], fview, fringe=fringe,
                            spec=r["spec"], frame=n, frames_per_period=fpp, code="core3d Swim", **src)
            del u
            frame_files.append(os.path.basename(path))
            frame_seconds += time.perf_counter() - tf
        if ck is not None:
            late = deadline is not None and time.time() > deadline
            if done == nsteps or late or (done % (every * m) == 0):
                save_checkpoint(done)
            stopped = late and done < nsteps
    seconds = time.perf_counter() - tstart - frame_seconds - io["checkpoint"]
    stepped = done - start
    rows = rows_now(done)
    hist = st.parse_history(rows)
    final = st.state()
    if frames_dir is not None and frame_files:
        swim_info = {"name": run_name(r), "gait": gait, "res": res, "box": list(box), "spec": r["spec"],
                     "code": "core3d Swim", "frames": len(frame_files), "frames_per_period": fpp,
                     "view": [list(v) for v in fview], "complete": done == nsteps, "dt": dt, "steps": done,
                     "steps_per_period": m, "fringe": None if fringe is None else fringe.label()}
        with open(os.path.join(frames_dir, "swim.json"), "w") as fh:
            json.dump(swim_info, fh, indent=1, default=float)
    nsteps_target, nsteps = nsteps, done
    xc = hist["xc"]

    def x_at(t):
        k = int(round(t / dt))
        return x0[0] if k <= 0 else float(xc[min(k, nsteps) - 1, 0])

    speed = lambda a, b: -(x_at(b) - x_at(a)) / (b - a)
    n_periods = int(math.floor(nsteps * dt + 1e-9))
    periods = [speed(k, k + 1) for k in range(n_periods)]
    t_fin = nsteps * dt
    w_start = max(0.0, t_fin - min(2.0, 0.5 * t_fin))
    last = slice(max(0, nsteps - m), nsteps)
    stride = max(1, m // 32)
    cells = int(np.prod(s["grid"].shape))
    cg = hist["cg"]
    out = {
        "code": "core3d Swim", "spec": r["spec"], "name": run_name(r), "gait": gait, "res": res, "box": list(box),
        "host": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pid": os.getpid(),
        "cells": list(s["grid"].shape), "dt": dt, "steps": nsteps, "steps_target": nsteps_target,
        "complete": nsteps == nsteps_target, "resumed_from_step": start,
        "fringe": None if fringe is None else {"label": fringe.label(), "ahead": list(fringe.ahead),
                                               "width": list(fringe.width), "tau": fringe.tau},
        "nu": nu, "w_t": extra["w_t"], "eps_cells": extra["eps_cells"], "midline": midline, "convection": conv,
        "coarse": st.coarse, "x0": list(x0), "steps_per_period": m, "window": list(st.window),
        "reach": float(s["measure"].reach), "dofs": 4, "influence": r["influence"], "tol": r["tol"],
        "cycle": r["cycle"],
        "finite": bool(all(np.all(np.isfinite(v)) for v in hist.values())) and bool(
            all(np.all(np.isfinite(c)) for c in final["u"])),
        "cg_max": int(np.max(cg)), "cg_mean": float(np.mean(cg)),
        "cg_per_step": float(np.sum(cg) / max(1, nsteps)),
        "cg_pressure_mean": float(np.mean(cg[:, :, 0])),
        "cg_residual_max": float(np.max(hist["residual"][:, :, 0])),
        "reused_residual_max": float(np.max(hist["residual"][:, 1, 1:])),
        "extent_max": float(np.max(hist["extent"])),
        "escape_steps": int(np.count_nonzero(hist["escape"])),
        "speed_periods": periods, "speed_window": [w_start, t_fin], "mean_forward_speed": speed(w_start, t_fin),
        "lateral_speed_mean_last_period": float(np.mean(hist["frame"][last, 1])),
        "vertical_speed_max_abs": float(np.max(np.abs(hist["frame"][:, 2]))),
        "yaw_half_range_last_period_deg": float(0.5 * np.degrees(np.ptp(hist["yaw"][last]))),
        "displacement_end": (xc[-1] - np.asarray(x0)).tolist(),
        "seconds": seconds, "stepped": stepped, "frame_seconds": frame_seconds,
        "checkpoint_seconds": io["checkpoint"], "frames": len(frame_files),
        "ms_per_step": 1e3 * seconds / max(1, stepped),
        "ns_per_cell_step": 1e9 * seconds / max(1, stepped) / cells, "setup_seconds": setup_seconds,
        "field_sha256": _hash((*final["u"], final["phi"])), "history_sha256": _hash([rows]),
        "checkpoint": checkpoint,
        "history": {"t": hist["t"][stride - 1::stride].tolist(),
                    "u_forward": (-hist["frame"][stride - 1::stride, 0]).tolist(),
                    "u_lateral": hist["frame"][stride - 1::stride, 1].tolist(),
                    "yaw_deg": np.degrees(hist["yaw"][stride - 1::stride]).tolist(),
                    "xc": xc[stride - 1::stride].tolist()},
    }
    print(f"SWV {r['spec']} steps {start}..{nsteps} of {nsteps_target} ms/step={out['ms_per_step']:.2f} "
          f"cg/step={out['cg_per_step']:.2f} speed={out['mean_forward_speed']:.6f}", flush=True)
    del st
    return out


class CheckpointLock:
    """One writer per checkpoint: the folder ``<checkpoint>.lock`` (``mkdir`` is atomic) is held for the whole run,
    with the holder's job, host and start time in ``owner``. A second run of the same checkpoint (another job's
    segment) waits until the lock is gone, at most ``wait`` seconds, then raises."""

    def __init__(self, checkpoint: str, wait: float = 7200.0, poll: float = 30.0):
        self.path, self.wait, self.poll = checkpoint.rstrip("/") + ".lock", float(wait), float(poll)
        self.waited = 0.0

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        t0 = time.time()
        while True:
            try:
                os.mkdir(self.path)
                break
            except FileExistsError:
                if time.time() - t0 > self.wait:
                    owner = ""
                    try:
                        with open(os.path.join(self.path, "owner")) as fh:
                            owner = fh.read().strip()
                    except OSError:
                        pass
                    raise RuntimeError(f"checkpoint lock {self.path} held for {self.wait:.0f} s ({owner})")
                time.sleep(self.poll)
        self.waited = time.time() - t0
        with open(os.path.join(self.path, "owner"), "w") as fh:
            fh.write(f"host={socket.gethostname()} pid={os.getpid()} "
                     f"since={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}" + "\n")
        print(f"SWV lock {self.path} taken after {self.waited:.0f} s", flush=True)
        return self

    def __exit__(self, *exc):
        try:
            os.remove(os.path.join(self.path, "owner"))
        except OSError:
            pass
        os.rmdir(self.path)
        print(f"SWV lock {self.path} released", flush=True)
        return False


QUICK_RUN = "carling:32:4x2x1:0.25/ax=-1.5/wx=0.5/ay=1.0/wy=0.5"
FULL_RUN = "carling:128:4x2x1:16/ax=-1.5/wx=0.5/ay=1.0/wy=0.5"


def _cells_per_length(runs) -> list[int]:
    """L/h of each run of a ``runs`` value (``gait:res:...``)."""
    return [int(r.split(":")[1]) for r in runs]


# The knobs of the swims (fluidcraft.harness.knobs), with the environment variables the case always read. A run is
# ``gait:res:box:t_end[...]`` (k4._parse_run); its L/h is the grid measure. Recorded: carling and kern_fast (B9a and B9b in the records) at L/h 64 to 256
# in the 4 x 2 x 1 window over 16 periods.
KNOBS = {"run": [
    Knob("runs", "strs", default=(FULL_RUN,), quick=(QUICK_RUN,), env="FLUIDCRAFT_EEL_3D_RUNS", role="resolution",
         recorded_range=(64, 256), judged_min=64, measure=_cells_per_length,
         doc="the swims, gait:res:box:t_end[:cycle[:influence[:tol]]][/key=value ...] each"),
    Knob("ckpt", "str", default=None, optional=True, env="FLUIDCRAFT_EEL_3D_CKPT", role="io", doc="checkpoint root"),
    Knob("every", "int", default=2, env="FLUIDCRAFT_EEL_3D_EVERY", role="io", doc="periods between checkpoints"),
    Knob("budget", "float", default=None, optional=True, env="FLUIDCRAFT_EEL_3D_BUDGET", role="run",
         doc="seconds before the runs stop at their next checkpoint"),
    Knob("frames", "int", default=0, env="FLUIDCRAFT_EEL_3D_FRAMES", role="io", doc="periods with frames at the end"),
    Knob("fpp", "int", default=24, env="FLUIDCRAFT_EEL_3D_FPP", role="io", doc="frames per period"),
    Knob("view", "str", default=None, optional=True, env="FLUIDCRAFT_EEL_3D_VIEW", role="io", doc="frame box"),
    Knob("lock_wait", "float", default=7200.0, env="FLUIDCRAFT_EEL_3D_LOCK_WAIT", role="io",
         doc="seconds a segment waits for the lock of its checkpoint"),
]}


def run_swims(quick: bool = False, out_dir: str = ".", spec: dict | None = None) -> dict:
    """``spec``: values of ``KNOBS["run"]`` (``None``: the environment variables or the defaults, as before)."""
    if spec is None:
        text = os.environ.get("FLUIDCRAFT_EEL_3D_RUNS", QUICK_RUN if quick else FULL_RUN)
        runs = [eel_setup_3d._parse_run(v) for v in text.replace("+", " ").split()]
        root = os.environ.get("FLUIDCRAFT_EEL_3D_CKPT")
        every = int(os.environ.get("FLUIDCRAFT_EEL_3D_EVERY", "2"))
        budget = os.environ.get("FLUIDCRAFT_EEL_3D_BUDGET")
        nframes = int(os.environ.get("FLUIDCRAFT_EEL_3D_FRAMES", "0"))
        fpp = int(os.environ.get("FLUIDCRAFT_EEL_3D_FPP", "24"))
        vtext = os.environ.get("FLUIDCRAFT_EEL_3D_VIEW")
        lock_wait = float(os.environ.get("FLUIDCRAFT_EEL_3D_LOCK_WAIT", "7200"))
    else:
        k = knobs.values(KNOBS["run"], spec, quick)
        runs = [eel_setup_3d._parse_run(v) for v in k["runs"]]
        root, every, budget, nframes, fpp, vtext, lock_wait = (k["ckpt"], k["every"], k["budget"], k["frames"],
                                                               k["fpp"], k["view"], k["lock_wait"])
    deadline = None if budget is None else time.time() + float(budget)
    view = None if not vtext else eel_movie_3d.parse_view(vtext.replace("/", ","))     # "/" for "," (scheduler variable lists)
    rows, skipped = [], []
    for r in runs:
        name = run_name(r)
        ckdir = None if root is None else os.path.join(root, name)
        if deadline is not None and time.time() > deadline and not (
                ckdir and os.path.exists(os.path.join(ckdir, "state.npz"))):
            skipped.append(r["spec"])
            continue
        go = lambda: swim(r, checkpoint=ckdir, every=every, deadline=deadline,
                          frames_dir=os.path.join(out_dir, "frames", name), frame_periods=nframes, fpp=fpp, view=view)
        if ckdir is None:
            row = go()
        else:
            with CheckpointLock(ckdir, wait=lock_wait) as lock:
                row = go()
            row["lock_waited_seconds"] = lock.waited
        rows.append(row)
        print(f"SWV {r['spec']} speed_periods={['%.5f' % v for v in row['speed_periods']]}", flush=True)
    checks = {"finite": all(r["finite"] for r in rows),
              "cg_below_maxiter": all(r["cg_max"] < 500 for r in rows),
              "extent_inside_window": all(r["extent_max"] < r["reach"] for r in rows),
              "no_escape": all(r["escape_steps"] == 0 for r in rows),
              "all_complete": all(r["complete"] for r in rows) and not skipped}
    return {"case": "SWV", "host": socket.gethostname(), "rows": rows, "not_started": skipped, "checks": checks,
            "passed": all(checks.values())}


CASES = {"run": run_swims}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(prog="fluidcraft.cases.bodies.eel_3d")
    p.add_argument("case", choices=sorted(CASES))
    p.add_argument("--out", default=None)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    out_dir = os.path.dirname(os.path.abspath(a.out)) if a.out else "."
    report = _conv.stamp(CASES[a.case](quick=a.quick, out_dir=out_dir))
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(json.dumps(report, indent=1, default=float))
    print(f"{a.case} passed={report['passed']} checks={report['checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
