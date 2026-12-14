"""BE: batched environments (:mod:`fluidcraft.cylinder_envs2d`) on one GPU: throughput, accuracy and a parameter sweep.

* ``throughput``: the channel cylinder of B2 (unsteady, vortex shedding), environments with different
  Reynolds numbers and rotation rates (and, with ``FLUIDCRAFT_BE_INFLOW=1``, peak inflow speeds).
  Environment-steps per second of the CUDA backend for N = 1, 2, 4, ... up to the device memory,
  against N runs of one environment in sequence (N times the time of one step of one environment).
  Timings start from the flow at Re 100 marched ``warm`` steps from B2's initial state.
* ``ref``: the same with the reference backend (``jax.vmap`` of the reference step) for the N of
  ``FLUIDCRAFT_BE_REF_NS``.
* ``heave``: the heaving cylinder (prescribed motion; reference backend), Re, amplitude and frequency
  spread over the batch, for the N of ``FLUIDCRAFT_BE_REF_NS``.
* ``accuracy``: one environment at Re 100 without rotation to ``t = 10 s`` (B2's 2D-2 run): c_Dmax,
  c_Lmax and the Strouhal number of the last 2 s, the comparison for the grid of a sweep.
* ``sweep``: ``len(re) x len(alpha)`` environments marched together; with ``warm_t`` > 0 they start from
  the flow at Re 100 marched ``warm_t`` seconds by one environment. Per environment the mean drag and
  lift coefficients, the lift amplitude and the Strouhal number of the last ``window`` seconds (written
  as an ``.npz`` with the force histories, for the figure script).

Run on a GPU with the extension built: ``python -m tests.benchmarks.batched_envs <task> [out.json]``;
settings through environment variables ``FLUIDCRAFT_BE_*`` (see :func:`main`).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from fluidcraft import cylinder_envs2d as E
from fluidcraft.cases.flows import schaefer_turek_2d

VARIANTS = {
    # name: (V-cycle dtype, Flow2D options), as tests.checks.step2d_lockstep.VARIANTS
    "base_graph_f32_tail": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1}),
    "base_graph_f64_tail": (np.float64, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1}),
    "fused_f32_tail_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1}),
    "fused_f64_tail_pdl": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1}),
}
UM_RANGE = (1.0, 1.8)          # peak inflow spread over the batch with FLUIDCRAFT_BE_INFLOW=1


def _spread(n: int, lo: float, hi: float, k: float, signed: bool = False):
    """``n`` values in [lo, hi] (or [-hi, hi] when ``signed``) from the additive sequence of ``k``."""
    x = (np.arange(n) * k) % 1.0
    return hi * (2.0 * x - 1.0) if signed else lo + (hi - lo) * x


def _device_memory():
    try:
        import subprocess

        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        used, total = (float(v) for v in out.split(","))
        return {"used_mib": used, "total_mib": total}
    except Exception as ex:          # noqa: BLE001 - the measurement does not depend on it
        return {"error": str(ex)}


def _channel_params(n, re_min, re_max, alpha_max, inflow):
    re = _spread(n, re_min, re_max, 0.6180339887498949)
    alpha = _spread(n, 0.0, alpha_max, 0.7548776662466927, signed=True)
    um = _spread(n, *UM_RANGE, 0.5698402909980532) if inflow else None
    return re, alpha, um


def _cuda_row(case, n, variant, warm_state, steps, re_min, re_max, alpha_max, inflow):
    dtype, opts = VARIANTS[variant]
    re, alpha, um = _channel_params(n, re_min, re_max, alpha_max, inflow)
    env = E.CylinderEnvs2D(case, n, backend="cuda", control_steps=1, mg_dtype=dtype, options=opts, probes=False, inflow=inflow)
    env.reset(re, alpha, um=um, state=warm_state)
    env.solver.advance(2)                                 # warm-up (graph capture)
    env.solver.synchronize()
    sec = min(env.solver.time_steps(steps) for _ in range(2))
    _, iters = env.solver.history()
    row = {"n": n, "seconds_per_step": sec, "env_steps_per_s": n / sec,
           "ns_per_cell_step": 1e9 * sec / (n * case.grid.size),
           "cg_iterations_mean": float(np.mean(iters[-steps:])), "memory": _device_memory()}
    del env
    return row


def _warm_state(case, variant, warm):
    """The flow at Re 100 without rotation after ``warm`` steps from B2's initial state (one environment, CUDA)."""
    dtype, opts = VARIANTS[variant]
    env = E.CylinderEnvs2D(case, 1, backend="cuda", control_steps=warm, mg_dtype=dtype, options=opts, probes=False)
    env.reset(100.0, 0.0)
    obs = env.step()
    u, phi = env.solver.state()
    out = (tuple(c[0] for c in u), phi[0])
    del env
    return out, obs


def throughput(level: int = 0, variant: str = "base_graph_f32_tail", steps: int = 20, warm: int = 3000,
               n_max: int = 1 << 16, ref_ns=(), ref_steps: int = 10, re_min: float = 60.0,
               re_max: float = 200.0, alpha_max: float = 1.0, ref_fresh: bool = False, inflow: bool = False) -> dict:
    case = E.CylinderChannel2D(level=level, re_min=re_min, alpha_max=alpha_max,
                             um_max=UM_RANGE[1] if inflow else None)
    out = {"case": "BE-throughput", "level": level, "shape": list(case.grid.shape), "cells": int(case.grid.size),
           "d_over_h": schaefer_turek_2d.DIAMETER / case.grid.h, "dt": case.dt, "variant": variant, "steps": steps,
           "warm_steps": warm, "ref_from": "initial" if ref_fresh else "warm", "re": [re_min, re_max],
           "alpha_max": alpha_max, "inflow": list(UM_RANGE) if inflow else None, "cuda": [], "ref": []}
    dtype, opts = VARIANTS[variant]
    warm_state, _ = _warm_state(case, variant, warm)
    np.savez_compressed(f"warm_state_L{level}.npz", u0=warm_state[0][0], u1=warm_state[0][1], phi=warm_state[1])
    # the reference backend: jax.vmap of the reference step
    import jax

    for n in ref_ns:
        try:
            re, alpha, _ = _channel_params(n, re_min, re_max, alpha_max, False)
            env = E.CylinderEnvs2D(case, n, backend="ref", control_steps=ref_steps, probes=False)
            env.reset(re, alpha, state=None if ref_fresh else warm_state)
            t0 = time.perf_counter()
            obs1 = env.step()                                     # compile and first run
            first = time.perf_counter() - t0
            jax.block_until_ready(env._u)
            t0 = time.perf_counter()
            obs = env.step()
            jax.block_until_ready(env._u)
            sec = (time.perf_counter() - t0) / ref_steps
            out["ref"].append({"n": n, "seconds_per_step": sec, "env_steps_per_s": n / sec,
                               "ns_per_cell_step": 1e9 * sec / (n * case.grid.size),
                               "cg_iterations_mean": float(np.mean(obs["iterations"])),
                               "cg_iterations_first_call": float(np.mean(obs1["iterations"])),
                               "finite": bool(np.all(np.isfinite(obs["c_d"])) and np.all(np.isfinite(obs1["c_d"]))),
                               "first_call_seconds": first})
            print(json.dumps({"ref_n": n, "env_steps_per_s": n / sec}), flush=True)
            del env
        except Exception as ex:          # noqa: BLE001
            out["ref"].append({"n": n, "error": f"{type(ex).__name__}: {ex}"[:400]})
            break
    # device bytes per environment, from the buffers of solvers of one and two environments
    sizes = []
    for n in (1, 2):
        env = E.CylinderEnvs2D(case, n, backend="cuda", control_steps=1, mg_dtype=dtype, options=opts, probes=False, inflow=inflow)
        sizes.append(sum(env.solver._s.bytes(k) for k in env.solver._s.names()))
        del env
    out["buffer_bytes"] = {"fixed": 2 * sizes[0] - sizes[1], "per_env": sizes[1] - sizes[0]}
    n = 1
    while n <= n_max:
        try:
            row = _cuda_row(case, n, variant, warm_state, steps, re_min, re_max, alpha_max, inflow)
        except Exception as ex:          # noqa: BLE001 - the first failure ends the sweep (memory)
            out["cuda_failed"] = {"n": n, "error": f"{type(ex).__name__}: {ex}"[:400]}
            break
        out["cuda"].append(row)
        print(json.dumps({"n": n, "env_steps_per_s": row["env_steps_per_s"]}), flush=True)
        best = max(r["env_steps_per_s"] for r in out["cuda"])
        if row["env_steps_per_s"] < 0.5 * best and os.environ.get("FLUIDCRAFT_BE_GUARD", "1") == "1":
            # the path stopped scaling: larger N only costs time
            out["cuda_stopped"] = {"n": n, "reason": "below half the best rate so far"}
            break
        n *= 2
    t1 = out["cuda"][0]["seconds_per_step"] if out["cuda"] else float("nan")
    for row in out["cuda"]:
        row["speedup_over_solo_sequence"] = row["n"] * t1 / row["seconds_per_step"]
    return out


def heave(level: int = 0, ns=(1, 8, 64), steps: int = 10, re_min: float = 60.0, re_max: float = 200.0,
          amplitude_max: float = 0.5, frequency_max: float = 0.4) -> dict:
    """Throughput of the heaving cylinder on the reference backend (prescribed motion, geometry per step)."""
    import jax

    case = E.HeavingCylinder2D(level=level, re_min=re_min, amplitude_max=amplitude_max, frequency_max=frequency_max)
    out = {"case": "BE-heave", "level": level, "shape": list(case.grid.shape), "cells": int(case.grid.size),
           "d_over_h": schaefer_turek_2d.DIAMETER / case.grid.h, "dt": case.dt, "steps": steps, "rows": []}
    for n in ns:
        try:
            re = _spread(n, re_min, re_max, 0.6180339887498949)
            amp = _spread(n, 0.0, amplitude_max, 0.7548776662466927)
            freq = _spread(n, 0.1, frequency_max, 0.5698402909980532)
            env = E.CylinderEnvs2D(case, n, backend="ref", control_steps=steps, probes=False)
            env.reset(re, amplitude=amp, frequency=freq)
            t0 = time.perf_counter()
            obs1 = env.step()
            first = time.perf_counter() - t0
            t0 = time.perf_counter()
            obs = env.step()
            jax.block_until_ready(env._u)
            sec = (time.perf_counter() - t0) / steps
            out["rows"].append({"n": n, "seconds_per_step": sec, "env_steps_per_s": n / sec,
                                "ns_per_cell_step": 1e9 * sec / (n * case.grid.size),
                                "cg_iterations_mean": float(np.mean(obs["iterations"])),
                                "finite": bool(np.all(np.isfinite(obs["c_d"])) and np.all(np.isfinite(obs1["c_d"]))),
                                "first_call_seconds": first})
            print(json.dumps({"heave_n": n, "env_steps_per_s": n / sec}), flush=True)
            del env
        except Exception as ex:          # noqa: BLE001
            out["rows"].append({"n": n, "error": f"{type(ex).__name__}: {ex}"[:400]})
            break
    return out


def heave_sweep(level: int = 1, re: float = 100.0, amplitude=None, frequency=None, t_end: float = 8.0,
                window: float = 4.0, chunk: int = 1000, out_npz: str | None = None) -> dict:
    """``len(amplitude) x len(frequency)`` heaving cylinders at one Reynolds number in one batch (reference
    backend): mean drag, lift amplitude and the dominant lift frequency of the last ``window`` seconds."""
    amplitude = np.linspace(0.0, 0.5, 8) if amplitude is None else np.asarray(amplitude, dtype=np.float64)
    frequency = np.linspace(0.1, 0.45, 16) if frequency is None else np.asarray(frequency, dtype=np.float64)
    aa, ff = np.meshgrid(amplitude, frequency, indexing="ij")
    aa, ff = aa.ravel(), ff.ravel()
    n = aa.size
    case = E.HeavingCylinder2D(level=level, re_min=re, amplitude_max=float(amplitude.max()),
                             frequency_max=float(frequency.max()))
    nsteps = E.steps_for(case, t_end)
    env = E.CylinderEnvs2D(case, n, backend="ref", control_steps=chunk, probes=False)
    env.reset(re, amplitude=aa, frequency=ff)
    cd, cl, ys = [], [], []
    start = time.perf_counter()
    done = 0
    while done < nsteps:
        k = min(chunk, nsteps - done)
        env.control_steps = k
        obs = env.step()
        cd.append(obs["c_d"])
        cl.append(obs["c_l"])
        ys.append(obs["y"])
        done += k
    seconds = time.perf_counter() - start
    cd, cl, ys = np.concatenate(cd, axis=1), np.concatenate(cl, axis=1), np.concatenate(ys, axis=1)
    t = case.dt * (np.arange(nsteps) + 0.5)
    sel = t >= t_end - window
    summary = []
    for e in range(n):
        c_l = cl[e, sel] - np.mean(cl[e, sel])
        spec = np.abs(np.fft.rfft(c_l * np.hanning(c_l.size)))
        freqs = np.fft.rfftfreq(c_l.size, case.dt) * schaefer_turek_2d.DIAMETER / case.ubar     # in units of f D / Ubar
        summary.append({"amplitude": float(aa[e]), "frequency": float(ff[e]),
                        "c_d_mean": float(np.mean(cd[e, sel])), "c_l_amplitude": float(0.5 * np.ptp(cl[e, sel])),
                        "lift_frequency": float(freqs[1 + np.argmax(spec[1:])]),
                        "finite": bool(np.all(np.isfinite(cd[e])) and np.all(np.isfinite(cl[e])))})
    out = {"case": "BE-heave-sweep", "level": level, "shape": list(case.grid.shape),
           "d_over_h": schaefer_turek_2d.DIAMETER / case.grid.h, "dt": case.dt, "steps": nsteps, "t_end": t_end, "window": window,
           "re": re, "envs": n, "amplitude": amplitude.tolist(), "frequency": frequency.tolist(), "seconds": seconds,
           "env_steps_per_s": n * nsteps / seconds, "all_finite": all(s["finite"] for s in summary),
           "summary": summary}
    if out_npz:
        np.savez_compressed(out_npz, amplitude=aa, frequency=ff, t=t, c_d=cd.astype(np.float32),
                            c_l=cl.astype(np.float32), y=ys.astype(np.float32), dt=case.dt)
    return out


def _strouhal(t, cl, ubar):
    s = np.where((cl[:-1] < 0.0) & (cl[1:] >= 0.0))[0]
    if len(s) < 3:
        return float("nan")
    ups = t[s] - cl[s] * (t[s + 1] - t[s]) / (cl[s + 1] - cl[s])
    return schaefer_turek_2d.DIAMETER / (float(np.mean(np.diff(ups))) * ubar)


def _march(env, nsteps, chunk):
    cd, cl, its = [], [], []
    done = 0
    while done < nsteps:
        k = min(chunk, nsteps - done)
        env.control_steps = k
        obs = env.step()
        cd.append(obs["c_d"])
        cl.append(obs["c_l"])
        its.append(obs["iterations"].astype(np.int16))
        done += k
    return np.concatenate(cd, axis=1), np.concatenate(cl, axis=1), np.concatenate(its, axis=1)


def accuracy(level: int = 1, variant: str = "base_graph_f32_tail", t_end: float = 10.0, window: float = 2.0,
             chunk: int = 2000) -> dict:
    """B2's 2D-2 (Re 100, no rotation) on one environment with the batch's step: c_Dmax, c_Lmax, St."""
    case = E.CylinderChannel2D(level=level, re_min=100.0)
    dtype, opts = VARIANTS[variant]
    env = E.CylinderEnvs2D(case, 1, backend="cuda", mg_dtype=dtype, options=opts, probes=False)
    env.reset(100.0, 0.0)
    nsteps = E.steps_for(case, t_end)
    start = time.perf_counter()
    cd, cl, _ = _march(env, nsteps, chunk)
    seconds = time.perf_counter() - start
    t = case.dt * (np.arange(nsteps) + 0.5)
    sel = t >= t[-1] - window
    c_l = cl[0, sel]
    return {"case": "BE-accuracy", "level": level, "shape": list(case.grid.shape), "d_over_h": schaefer_turek_2d.DIAMETER / case.grid.h,
            "dt": case.dt, "steps": nsteps, "seconds": seconds, "variant": variant,
            "c_d_max": float(np.max(cd[0, sel])), "c_l_max": float(np.max(c_l)),
            "st": _strouhal(t[sel], c_l - 0.5 * (c_l.max() + c_l.min()), case.ubar),
            "reference": schaefer_turek_2d.REFERENCE["2D-2"]}


def sweep(level: int = 0, re=None, alpha=None, t_end: float = 8.0, window: float = 3.0,
          variant: str = "base_graph_f32_tail", chunk: int = 500, out_npz: str | None = None,
          warm_t: float = 0.0) -> dict:
    re = np.linspace(60.0, 200.0, 16) if re is None else np.asarray(re, dtype=np.float64)
    alpha = np.linspace(0.0, 1.5, 16) if alpha is None else np.asarray(alpha, dtype=np.float64)
    rr, aa = np.meshgrid(re, alpha, indexing="ij")
    rr, aa = rr.ravel(), aa.ravel()
    n = rr.size
    case = E.CylinderChannel2D(level=level, re_min=float(min(re.min(), 100.0)), alpha_max=float(np.max(np.abs(alpha))))
    nsteps = E.steps_for(case, t_end)
    dtype, opts = VARIANTS[variant]
    state, warm_seconds = None, 0.0
    if warm_t > 0.0:
        start = time.perf_counter()
        state, _ = _warm_state(case, variant, E.steps_for(case, warm_t))
        warm_seconds = time.perf_counter() - start
    env = E.CylinderEnvs2D(case, n, backend="cuda", control_steps=chunk, mg_dtype=dtype, options=opts, probes=False)
    env.reset(rr, aa, state=state)
    start = time.perf_counter()
    cd, cl, its = _march(env, nsteps, chunk)
    seconds = time.perf_counter() - start
    t = case.dt * (np.arange(nsteps) + 0.5)
    sel = t >= t_end - window
    summary = []
    for e in range(n):
        c_l = cl[e, sel]
        summary.append({"re": float(rr[e]), "alpha": float(aa[e]), "c_d_mean": float(np.mean(cd[e, sel])),
                        "c_d_max": float(np.max(cd[e, sel])), "c_l_mean": float(np.mean(c_l)),
                        "c_l_amplitude": float(0.5 * np.ptp(c_l)), "c_l_max": float(np.max(c_l)),
                        "st": _strouhal(t[sel], c_l - np.mean(c_l), case.ubar),
                        "finite": bool(np.all(np.isfinite(cd[e])) and np.all(np.isfinite(cl[e])))})
    out = {"case": "BE-sweep", "level": level, "shape": list(case.grid.shape), "d_over_h": schaefer_turek_2d.DIAMETER / case.grid.h,
           "dt": case.dt, "steps": nsteps, "t_end": t_end, "window": window, "variant": variant, "envs": n,
           "warm_t": warm_t, "warm_seconds": warm_seconds,
           "re": re.tolist(), "alpha": alpha.tolist(), "seconds": seconds,
           "env_steps_per_s": n * nsteps / seconds, "cg_iterations_mean": float(np.mean(its)),
           "all_finite": all(s["finite"] for s in summary), "summary": summary}
    if out_npz:
        np.savez_compressed(out_npz, re=rr, alpha=aa, t=t, c_d=cd.astype(np.float32), c_l=cl.astype(np.float32),
                            dt=case.dt)
    return out


def main(argv=None) -> int:
    import jax

    jax.config.update("jax_enable_x64", True)
    argv = sys.argv[1:] if argv is None else argv
    what = argv[0] if argv else "throughput"
    path = argv[1] if len(argv) > 1 else None
    env = os.environ.get
    level = int(env("FLUIDCRAFT_BE_LEVEL", "0"))
    variant = env("FLUIDCRAFT_BE_VARIANT", "base_graph_f32_tail")
    ns = tuple(int(v) for v in env("FLUIDCRAFT_BE_REF_NS", "1 8 64").replace("+", " ").split())
    if what in ("throughput", "ref"):
        # "ref" times the reference backend alone (its own process: JAX keeps the memory it has taken)
        res = throughput(level=level, variant=variant,
                         steps=int(env("FLUIDCRAFT_BE_STEPS", "20")), warm=int(env("FLUIDCRAFT_BE_WARM", "3000")),
                         n_max=0 if what == "ref" else int(env("FLUIDCRAFT_BE_NMAX", str(1 << 16))),
                         ref_ns=ns if what == "ref" else (),
                         ref_fresh=env("FLUIDCRAFT_BE_REF_FRESH", "0") == "1",
                         inflow=env("FLUIDCRAFT_BE_INFLOW", "0") == "1")
    elif what == "heave_sweep":
        na, nf = (int(v) for v in env("FLUIDCRAFT_BE_HGRID", "8+16").replace("+", " ").split())
        res = heave_sweep(level=level, re=float(env("FLUIDCRAFT_BE_RE", "100")),
                          amplitude=np.linspace(0.0, 0.5, na), frequency=np.linspace(0.1, 0.45, nf),
                          t_end=float(env("FLUIDCRAFT_BE_T_END", "8")), window=float(env("FLUIDCRAFT_BE_WINDOW", "4")),
                          out_npz=(path[:-5] + ".npz") if path and path.endswith(".json") else None)
    elif what == "heave":
        res = heave(level=level, ns=ns)
    elif what == "accuracy":
        res = accuracy(level=level, variant=variant)
    elif what == "sweep":
        nre, nal = (int(v) for v in env("FLUIDCRAFT_BE_GRID", "16+16").replace("+", " ").split())
        res = sweep(level=level,
                    re=np.linspace(float(env("FLUIDCRAFT_BE_RE_MIN", "60")), float(env("FLUIDCRAFT_BE_RE_MAX", "200")), nre),
                    alpha=np.linspace(0.0, float(env("FLUIDCRAFT_BE_ALPHA_MAX", "1.5")), nal),
                    t_end=float(env("FLUIDCRAFT_BE_T_END", "8")), window=float(env("FLUIDCRAFT_BE_WINDOW", "3")),
                    variant=variant, warm_t=float(env("FLUIDCRAFT_BE_WARM_T", "0")),
                    out_npz=(path[:-5] + ".npz") if path and path.endswith(".json") else None)
    else:
        raise SystemExit(f"unknown task {what!r}: throughput, ref, heave, accuracy or sweep")
    text = json.dumps(res, indent=1, default=float)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text[-3000:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
