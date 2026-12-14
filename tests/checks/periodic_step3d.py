"""D2: the 3D step on the periodic box (``fluidcraft.cuda.step3d``) against the reference layer, and the 3D
Taylor-Green vortex at Re 1600 to t* = 10 against the spectral reference.

* ``D2``: correctness on 32^3 to 128^3, periodic box. Taylor-Green without a body (mu0 = 1,
  the mixing is the identity) and a fixed sphere (BDIM weights of :func:`fluidcraft.ref.bdim.measure`,
  diameter n/4 cells, eps = 1 cell) in a Taylor-Green flow plus a uniform stream. Each variant
  runs ``steps`` steps twice from the same state: the two runs must agree bitwise (velocity,
  potential, per-step CG iterations and residuals, time). float64 V-cycle: against
  :func:`fluidcraft.ref.stepper.make_immersed_step` (same grid, same steps, same dt policy) the
  velocity must agree within 1e-10 (max norm, relative) and the CG iterations of every step
  must be equal. float32 V-cycle: against the same step composed with
  :func:`fluidcraft.ref.multigrid.make_vcycle_single` (iterations reported) and against the
  float64 reference (velocity within max(1e-9, 10 tol)). The device diagnostics (E_k,
  enstrophy, max |u|, max |D u|) are checked against numpy on the final state.
* ``D2L``: the whole run to t* = 10 (samples every 0.05, as fluidcraft.cases.flows.taylor_green_re1600_3d), wall clock of
  the stepping alone (the device synchronized after each step, diagnostics timed apart),
  E_k(t), -dE_k/dt, 2 nu enstrophy, the metrics against the spectral reference, and each run against the
  tightest tolerance of the same grid and step policy.

The B21 pieces (initial field, time-step rule, metrics) are copied from an earlier B21 module,
marked where they are.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim, ops, stepper
from fluidcraft.ref import multigrid as mg
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import solve_weighted
from fluidcraft.cases.common import convection_scheme as _conv
from fluidcraft.cases.common.box_flow_3d import no_body  # noqa: F401  (moved there; kept importable from here)

FP64_TOL = 1e-10
RE = 1600.0
NU = 1.0 / RE
U_REF = 1.0
T_END = 10.0
OUT_EVERY = 0.05
REFERENCE_FILE = Path(importlib.import_module("fluidcraft.cases").__file__).parent / "data" / "tgv_re1600_spectral512.dat"
REFERENCE = {"eps_peak": 0.012858, "t_peak": 8.974, "ek_10": 0.074479, "ek_20": 0.021567}
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _env_list(name, default):
    v = os.environ.get(name)
    return default if not v else [s for s in v.replace(",", " ").split() if s]


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b)) / (scale if scale > 0.0 else 1.0))


def _rel_u(a, b) -> float:
    scale = max(float(np.max(np.abs(c))) for c in b)
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(a, b)) / (scale or 1.0)


def state_hash(u, phi=None) -> str:
    m = hashlib.sha256()
    for c in tuple(u) + (() if phi is None else (phi,)):
        m.update(np.ascontiguousarray(np.asarray(c, dtype=np.float64)).tobytes())
    return m.hexdigest()


# --------------------------------------------------------------------------- flow (from b21.py)

def initial_velocity(n: int, length: float = 2.0 * np.pi):
    """The Taylor-Green field on the faces (b21.initial_velocity, numpy, by broadcasting).

    u = sin x cos y cos z, v = -cos x sin y cos z, w = 0 with (x, y, z) the coordinates of axes
    0, 1, 2; component d on the lower d-faces. Same products in the same order as b21.
    """
    h = length / n
    face = np.arange(n) * h
    centre = (np.arange(n) + 0.5) * h
    u0 = np.sin(face)[:, None, None] * np.cos(centre)[None, :, None] * np.cos(centre)[None, None, :]
    u1 = -np.cos(centre)[:, None, None] * np.sin(face)[None, :, None] * np.cos(centre)[None, None, :]
    return (np.ascontiguousarray(u0), np.ascontiguousarray(u1), np.zeros((n, n, n)))


def outflow_max(u):
    """b21.outflow_max: the largest sum over a cell of its outflow face velocities."""
    out = sum(jnp.maximum(jnp.roll(c, -1, axis=d), 0.0) - jnp.minimum(c, 0.0) for d, c in enumerate(u))
    return jnp.max(out)


def time_step(policy: str, coef: float, h: float, nu: float):
    """b21.time_step: ``dt(u)``; "fixed": coef h / U, "adaptive": coef / (F / h + 5 nu / h^2)."""
    if policy == "fixed":
        return lambda u: jnp.asarray(coef * h / U_REF, dtype=u[0].dtype)
    if policy == "adaptive":
        return lambda u: coef / (outflow_max(u) / h + 5.0 * nu / (h * h))
    raise ValueError(f"unknown policy {policy!r}")


def load_reference(path: Path = REFERENCE_FILE) -> dict:
    """b21.load_reference: t, E_k, eps = -dE_k/dt, enstrophy of the spectral 512^3 solution."""
    data = np.loadtxt(path, comments="#")
    return {"t": data[:, 0], "ek": data[:, 1], "eps": data[:, 2], "enstrophy": data[:, 3]}


def _peak(t, y):
    """b21._peak: time and value of the maximum from the parabola through the largest sample and its neighbours."""
    k = int(np.argmax(y))
    if k == 0 or k == len(y) - 1:
        return float(t[k]), float(y[k])
    t0, t1, t2 = t[k - 1], t[k], t[k + 1]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    a = ((y2 - y1) / (t2 - t1) - (y1 - y0) / (t1 - t0)) / (t2 - t0)
    b = (y1 - y0) / (t1 - t0) - a * (t0 + t1)
    if a >= 0.0:
        return float(t1), float(y1)
    tp = -b / (2.0 * a)
    yp = y0 + (y1 - y0) / (t1 - t0) * (tp - t0) + a * (tp - t0) * (tp - t1)
    return float(tp), float(yp)


def _interp_at(t, y, at: float):
    if at < t[0] or at > t[-1]:
        return None
    return float(np.interp(at, t, y))


def metrics(t, ek, enstrophy, nu: float = NU, ref: dict | None = None, t_max: float = T_END) -> dict:
    """b21.metrics: peak dissipation, E_k(10, 20), the L2 error of eps(t) on [0, t_max] (DeBonis)."""
    ref = load_reference() if ref is None else ref
    t, ek, z = (np.asarray(a, dtype=np.float64) for a in (t, ek, enstrophy))
    keep = np.concatenate([[True], np.diff(t) > 0.0])
    t, ek, z = t[keep], ek[keep], z[keep]
    tm = 0.5 * (t[1:] + t[:-1])
    eps = -np.diff(ek) / np.diff(t)
    visc = 2.0 * nu * 0.5 * (z[1:] + z[:-1])
    tp, ep = _peak(tm, eps)
    tz, zp = _peak(t, z)
    sel = tm <= t_max + 1e-12
    ts, es, vs = tm[sel], eps[sel], visc[sel]
    eref = np.interp(ts, ref["t"], ref["eps"])

    def l2(values):
        num = _trapezoid((values - eref) ** 2, ts)
        den = _trapezoid(eref ** 2, ts)
        return float(math.sqrt(num / den))

    out = {
        "eps_peak": ep, "t_peak": tp,
        "eps_peak_error": (ep - REFERENCE["eps_peak"]) / REFERENCE["eps_peak"],
        "t_peak_error": tp - REFERENCE["t_peak"],
        "enstrophy_peak": zp, "t_enstrophy_peak": tz,
        "eps_l2_error": l2(es), "visc_l2_error": l2(vs),
        "numerical_dissipation_mean": float(_trapezoid(es - vs, ts) / (ts[-1] - ts[0])),
        "numerical_dissipation_rel": float(_trapezoid(es - vs, ts) / _trapezoid(es, ts)),
        "t_last": float(t[-1]),
    }
    for key, at in (("ek_10", 10.0), ("ek_20", 20.0)):
        v = _interp_at(t, ek, at)
        out[key] = v
        out[key + "_error"] = None if v is None else (v - REFERENCE[key]) / REFERENCE[key]
    return out


# --------------------------------------------------------------------------- geometry

def sphere_immersion(n: int, eps_cells: float = 1.0):
    """BDIM data of a fixed sphere of diameter n/4 cells at the centre of the box (bdim.measure)."""
    grid = Grid.periodic_box(n, 3)
    centre = (np.pi, np.pi, np.pi)
    radius = n / 8.0 * grid.h

    def sdf(points):
        rel = [p - c for p, c in zip(points, centre)]
        r = jnp.sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
        safe = jnp.where(r > 0.0, r, 1.0)
        return r - radius, tuple(q / safe for q in rel)

    def velocity(points):
        return tuple(jnp.zeros_like(points[0]) for _ in range(3))

    return bdim.measure(grid, sdf, velocity, eps_cells=eps_cells)


def initial_state(n: int, geometry: str):
    u = initial_velocity(n)
    if geometry == "sphere":
        u = (u[0] + 0.5, u[1] + 0.25, u[2])
    return u


# --------------------------------------------------------------------------- reference runs

_REF_STEPS = {}


def ref_step(h, nu, cycle="f64", maxiter=500):
    """The jitted reference step ``(u, phi, imm, dt, tol) -> (u, phi, iterations)``, one per grid.

    "f64": :func:`fluidcraft.ref.stepper.make_immersed_step` as it is (its V-cycle is
    :func:`fluidcraft.ref.multigrid.make_vcycle`). "f32": the same step composed of the same
    reference functions with :func:`fluidcraft.ref.multigrid.make_vcycle_single` as the
    preconditioner (flexible CG). ``dt`` and ``tol`` are arguments, so one compilation serves
    every case of a grid.
    """
    key = (float(h), float(nu), cycle, int(maxiter))
    if key in _REF_STEPS:
        return _REF_STEPS[key]
    if cycle == "f64":
        @jax.jit
        def one(u, phi, imm, dt, tol):
            un, phin, _, it = stepper.make_immersed_step(h, nu, dt, tol=tol, maxiter=maxiter)(u, phi, imm)
            return un, phin, it
    else:
        base_rhs = stepper.make_rhs(h, nu)

        @jax.jit
        def one(u, phi, imm, dt, tol):
            pre = mg.make_vcycle_single(imm.mu0, h)

            def project(w, x0):
                rhs = ops.divergence(w, h) - imm.sigma
                x, it, _ = solve_weighted(rhs, imm.mu0, h, x0=x0, tol=tol, maxiter=maxiter, precond=pre)
                g = ops.gradient(x, h)
                return tuple(wd - m * gd for wd, m, gd in zip(w, imm.mu0, g)), x, it

            f1 = tuple(ud + dt * rd for ud, rd in zip(u, base_rhs(u)))
            u1, phi1, it1 = project(bdim.mix(f1, imm, h), phi)
            mixed, _ = stepper.corrector_input(u, u1, base_rhs(u1), dt, imm, h, bdim.mix, "once")
            u2, phi2, it2 = project(mixed, 0.5 * phi1)
            return u2, 2.0 * phi2, it1 + it2

    _REF_STEPS[key] = one
    return one


def ref_run(u0, imm, h, nu, steps, policy, coef, tol, cycle="f64", maxiter=500):
    """``steps`` reference steps from ``u0`` with ``phi = 0`` (see :func:`ref_step`)."""
    dt_of = time_step(policy, coef, h, nu)
    one = ref_step(h, nu, cycle, maxiter)
    u = tuple(jnp.asarray(c) for c in u0)
    phi = jnp.zeros_like(u[0])
    tol_j = jnp.asarray(tol, dtype=jnp.float64)
    its, dts = [], []
    t0 = time.perf_counter()
    for _ in range(steps):
        dt = dt_of(u)
        u, phi, it = one(u, phi, imm, dt, tol_j)
        its.append(int(it))
        dts.append(float(dt))
    return {"u": tuple(np.asarray(c) for c in u), "phi": np.asarray(phi), "iters": its, "dts": dts,
            "seconds": time.perf_counter() - t0}


def np_diagnostics(u, h):
    """E_k, enstrophy, max |u_d|, max |D u| in numpy (b21.diagnostics)."""
    cells = u[0].size
    ek = 0.5 * sum(float(np.sum(c * c)) for c in u) / cells
    total = 0.0
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        w = (u[b] - np.roll(u[b], 1, axis=a)) / h - (u[a] - np.roll(u[a], 1, axis=b)) / h
        total += float(np.sum(w * w))
    div = sum(np.roll(u[d], -1, axis=d) - u[d] for d in range(3)) / h
    return {"ek": ek, "enstrophy": 0.5 * total / cells, "umax": max(float(np.max(np.abs(c))) for c in u),
            "max_div": float(np.max(np.abs(div)))}


# --------------------------------------------------------------------------- D2

D2_CASES = [
    # name, n, geometry, cycle, policy, coef, tol, steps, tail
    ("tgv32_f64", 32, "box", "f64", "fixed", 0.25, 1e-10, 20, None),
    ("tgv32_f64_tail", 32, "box", "f64", "fixed", 0.25, 1e-10, 20, "auto"),
    ("tgv64_f64", 64, "box", "f64", "fixed", 0.25, 1e-10, 20, "auto"),
    ("tgv64_f64_adaptive", 64, "box", "f64", "adaptive", 1.0, 1e-10, 20, "auto"),
    ("tgv64_f32", 64, "box", "f32", "fixed", 0.25, 1e-10, 20, "auto"),
    ("tgv64_f32_adaptive_1e-4", 64, "box", "f32", "adaptive", 1.0, 1e-4, 20, "auto"),
    ("sphere32_f64", 32, "sphere", "f64", "fixed", 0.25, 1e-10, 20, None),
    ("sphere64_f64", 64, "sphere", "f64", "fixed", 0.25, 1e-10, 20, "auto"),
    ("sphere64_f64_adaptive", 64, "sphere", "f64", "adaptive", 1.0, 1e-10, 20, "auto"),
    ("sphere64_f32", 64, "sphere", "f32", "fixed", 0.25, 1e-10, 20, "auto"),
    ("sphere64_f32_1e-6", 64, "sphere", "f32", "fixed", 0.25, 1e-6, 20, "auto"),
    ("tgv128_f64_adaptive", 128, "box", "f64", "adaptive", 1.0, 1e-10, 10, "auto"),
    ("sphere128_f32_adaptive_1e-4", 128, "sphere", "f32", "adaptive", 1.0, 1e-4, 10, "auto"),
    # the extrapolated warm start: other CG iterations, the same solution to the tolerance
    ("tgv64_f64_adaptive_extrap", 64, "box", "f64", "adaptive", 1.0, 1e-10, 20, "auto", {"warm": "extrapolate"}),
    ("tgv64_f32_adaptive_1e-4_extrap", 64, "box", "f32", "adaptive", 1.0, 1e-4, 20, "auto",
     {"warm": "extrapolate"}),
    ("sphere64_f32_adaptive_1e-6_extrap", 64, "sphere", "f32", "adaptive", 1.0, 1e-6, 20, "auto",
     {"warm": "extrapolate"}),
    ("tgv128_f32_adaptive_1e-4_extrap", 128, "box", "f32", "adaptive", 1.0, 1e-4, 10, "auto",
     {"warm": "extrapolate"}),
]


def make_core(n, geometry, cycle, policy, coef, tol, tail="auto", lz=0, imm=None, hier=None, fuse=0,
              warm="reference"):
    """The device step of a case: :class:`fluidcraft.cuda.step3d.Flow3D` on the all-periodic box of ``n`` cells per
    direction, with the sphere's immersion for ``geometry="sphere"``; ``hier`` a hierarchy to reuse."""
    from fluidcraft.cuda import step3d as c3

    grid = Grid.periodic_box(n, 3)
    h = grid.h
    dt = coef * h / U_REF if policy == "fixed" else 0.0
    if geometry == "sphere" and imm is None:
        imm = sphere_immersion(n)
    dtype = np.float64 if cycle == "f64" else np.float32
    st = c3.Flow3D(grid, NU, dt, (None, None, None), policy=policy, coef=coef, tol=tol, mg_dtype=dtype, tail=tail,
                   lz=lz, imm=imm if geometry == "sphere" else None, fuse=bool(fuse), warm=warm, _hier=hier)
    return st, imm, h


def run_cuda(st, u0, steps):
    st.set_state(u0)
    st.advance(steps)
    u, phi = st.state()
    hist = st.history(steps)
    return {"u": u, "phi": phi, "hist": hist, "time": st.time_state(), "diag": st.diagnostics(),
            "hash": state_hash(u, phi)}


def run_case(name, n, geometry, cycle, policy, coef, tol, steps, tail, opts=None):
    opts = dict(opts or {})
    warm = opts.get("warm", "reference")
    t0 = time.perf_counter()
    st, imm, h = make_core(n, geometry, cycle, policy, coef, tol, tail, warm=warm)
    setup = time.perf_counter() - t0
    u0 = initial_state(n, geometry)
    a = run_cuda(st, u0, steps)
    b = run_cuda(st, u0, steps)
    ha, hb = a["hist"], b["hist"]
    repeat = bool(a["hash"] == b["hash"] and a["time"] == b["time"]
                  and all(np.asarray(ha[k]).tobytes() == np.asarray(hb[k]).tobytes() for k in ha))
    imm_ref = imm if geometry == "sphere" else no_body((n, n, n), h)
    ref = ref_run(u0, imm_ref, h, NU, steps, policy, coef, tol, "f64")
    cuda_iters = [int(x + y) for x, y in zip(ha["iters1"], ha["iters2"])]
    out = {"n": n, "geometry": geometry, "cycle": cycle, "policy": policy, "coef": coef, "tol": tol, "warm": warm,
           "steps": steps, "tail_level": st.tail_level, "setup_s": setup, "describe": st.describe(),
           "repeat_bitwise": repeat, "hash": a["hash"],
           "cuda_iters": cuda_iters, "ref_iters": ref["iters"],
           "cuda_iters_per_solve": [[int(x), int(y)] for x, y in zip(ha["iters1"], ha["iters2"])],
           "relres_max": float(max(np.max(ha["relres1"]), np.max(ha["relres2"]))),
           "rel_u": _rel_u(a["u"], ref["u"]), "rel_phi": _rel(a["phi"], ref["phi"]),
           "rel_phi_mean_removed": _rel(a["phi"] - a["phi"].mean(), ref["phi"] - ref["phi"].mean()),
           "dt_rel": float(np.max(np.abs(np.asarray(ha["dt"]) - np.asarray(ref["dts"]))
                                  / np.abs(np.asarray(ref["dts"])))),
           "t_end": a["time"]["t"], "ref_t_end": float(sum(ref["dts"])), "ref_s": ref["seconds"]}
    if geometry == "box":
        # the fused predictor and CG start must give the unfused results bit for bit
        sf, _, _ = make_core(n, geometry, cycle, policy, coef, tol, tail, hier=st.hier, fuse=1, warm=warm)
        fz = run_cuda(sf, u0, steps)
        out["fused_describe"] = sf.describe().splitlines()[0]
        out["fused_bitwise"] = bool(fz["hash"] == a["hash"] and fz["time"] == a["time"]
                                    and all(np.asarray(fz["hist"][k]).tobytes() == np.asarray(ha[k]).tobytes()
                                            for k in ha))
        del sf
    nd = np_diagnostics(a["u"], h)
    out["diag_device"] = a["diag"]
    out["diag_numpy"] = nd
    out["diag_rel"] = {k: abs(a["diag"][k] - nd[k]) / max(abs(nd[k]), 1e-300) for k in nd}
    diag_ok = all(v < 1e-12 for k, v in out["diag_rel"].items() if k != "max_div") and \
        abs(a["diag"]["max_div"] - nd["max_div"]) <= 1e-12 * max(1.0, nd["max_div"])
    fused_ok = out.get("fused_bitwise", True)
    if warm != "reference":
        # other iterations than the reference; the solution must agree to the tolerance
        bound = max(1e-9, 10.0 * tol)
        out["rel_u_bound"] = bound
        out["iterations_saved"] = int(sum(ref["iters"]) - sum(cuda_iters))
        out["passed"] = bool(repeat and fused_ok and out["rel_u"] <= bound and out["relres_max"] <= tol and diag_ok)
    elif cycle == "f64":
        out["passed"] = bool(repeat and fused_ok and cuda_iters == ref["iters"] and out["rel_u"] < FP64_TOL
                             and diag_ok)
    if cycle == "f32":
        ref32 = ref_run(u0, imm_ref, h, NU, steps, policy, coef, tol, "f32")
        out["ref_f32_iters"] = ref32["iters"]
        out["rel_u_to_f32_ref"] = _rel_u(a["u"], ref32["u"])
        out["iters_equal_f32_ref"] = cuda_iters == ref32["iters"]
        if warm == "reference":
            bound = max(1e-9, 10.0 * tol)
            out["rel_u_bound"] = bound
            out["passed"] = bool(repeat and fused_ok and out["rel_u"] <= bound and out["relres_max"] <= tol
                                 and diag_ok)
    del st
    gc.collect()
    return out


def run(quick: bool = False) -> dict:
    names = _env_list("FLUIDCRAFT_D2_CASES", [c[0] for c in D2_CASES])
    cases = [c for c in D2_CASES if c[0] in names]
    if quick:
        cases = [c for c in cases if c[1] <= 32]
    out = {"case": "D2", "cases": {}}
    ok = True
    for c in cases:
        try:
            r = run_case(*c)
        except Exception as ex:  # report and go on
            import traceback
            r = {"error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc(), "passed": False}
        out["cases"][c[0]] = r
        ok &= bool(r.get("passed"))
        print(c[0], {k: r.get(k) for k in ("cuda_iters", "ref_iters", "rel_u", "rel_phi", "dt_rel", "relres_max",
                                          "repeat_bitwise", "fused_bitwise", "diag_rel", "passed", "error")},
              flush=True)
    out["passed"] = ok
    return out


# --------------------------------------------------------------------------- D2L


def long_run(n, policy, coef, tol, cycle="f32", t_end=T_END, out_every=OUT_EVERY, hier=None, log=None, fuse=0,
             warm="reference"):
    t0 = time.perf_counter()
    st, _, h = make_core(n, "box", cycle, policy, coef, tol, "auto", hier=hier, fuse=fuse, warm=warm)
    setup = time.perf_counter() - t0
    st.set_state(initial_velocity(n))
    d = st.diagnostics()
    times, steps = [0.0], [0]
    ek, z, umax, mdiv = [d["ek"]], [d["enstrophy"]], [d["umax"]], [d["max_div"]]
    wall = diag_s = 0.0
    nout = int(math.ceil(t_end / out_every - 1e-9))
    for j in range(1, nout + 1):
        t_next = min(j * out_every, t_end)
        a = time.perf_counter()
        st.run_until(t_next)
        b = time.perf_counter()
        d = st.diagnostics()
        c = time.perf_counter()
        wall += b - a
        diag_s += c - b
        ts = st.time_state()
        times.append(ts["t"])
        steps.append(ts["step"])
        ek.append(d["ek"])
        z.append(d["enstrophy"])
        umax.append(d["umax"])
        mdiv.append(d["max_div"])
        if not all(np.isfinite([d["ek"], d["enstrophy"]])):
            break
        if log is not None and (j % 40 == 0 or j == nout):
            log(f"n={n} {policy}:{coef:g} tol={tol:g} t={ts['t']:.3f} steps={ts['step']} Ek={d['ek']:.6f} "
                f"Z={d['enstrophy']:.4f} {wall:.2f}s")
    nsteps = steps[-1]
    hist = st.history(nsteps)
    it = np.concatenate([hist["iters1"], hist["iters2"]]) if nsteps else np.zeros(1)
    u, phi = st.state()
    finite = bool(np.all(np.isfinite(ek)))
    rec = {"n": n, "cells": n ** 3, "h": h, "nu": NU, "policy": policy, "coef": coef, "tol": tol, "cycle": cycle,
           "fuse": fuse, "warm": warm,
           "t_end": t_end, "out_every": out_every, "steps": nsteps, "seconds": wall, "diag_seconds": diag_s,
           "setup_seconds": setup, "ms_per_step": 1e3 * wall / max(nsteps, 1),
           "ns_per_cell_step": 1e9 * wall / max(nsteps * n ** 3, 1),
           "dt_min": float(hist["dt"].min()) if nsteps else None, "dt_max": float(hist["dt"].max()) if nsteps else None,
           "dt_mean": times[-1] / max(nsteps, 1), "cfl_mean": times[-1] / max(nsteps, 1) * U_REF / h,
           "cg_iterations_per_solve": float(it.mean()), "cg_iterations_max": int(it.max()),
           "relres_max": float(max(hist["relres1"].max(), hist["relres2"].max())) if nsteps else None,
           "finite": finite, "state_sha256": state_hash(u, phi), "describe": st.describe(),
           "series": {"t": times, "ek": ek, "enstrophy": z, "umax": umax, "max_div": mdiv, "steps_at": steps,
                      "dt": hist["dt"].tolist() if nsteps else [],
                      "iters1": hist["iters1"].tolist() if nsteps else [],
                      "iters2": hist["iters2"].tolist() if nsteps else []}}
    if finite and times[-1] >= t_end - 1e-9:
        rec["metrics"] = metrics(times, ek, z, NU, t_max=min(T_END, t_end))
    del st
    gc.collect()
    return rec


def _eps_series(t, ek):
    """eps = -dE_k/dt at the midpoints of the samples (repeated samples dropped, as b21.metrics)."""
    t, ek = np.asarray(t, dtype=np.float64), np.asarray(ek, dtype=np.float64)
    keep = np.concatenate([[True], np.diff(t) > 0.0])
    t, ek = t[keep], ek[keep]
    return 0.5 * (t[1:] + t[:-1]), -np.diff(ek) / np.diff(t)


def compare_series(rec, ref, t_max: float = T_END):
    """A run against another run of the same discretization: E_k and enstrophy at our sample times,
    and the L2 difference of eps(t) on [0, t_max] relative to the spectral eps (the denominator of
    the metric), to set beside the discretization error (a solver tolerance must
    move a result by less than a hundredth of its discretization error)."""
    t, tr = np.asarray(rec["series"]["t"]), np.asarray(ref["t"])
    sel = t <= min(tr[-1], rec["t_end"])
    ek = np.asarray(rec["series"]["ek"])[sel]
    z = np.asarray(rec["series"]["enstrophy"])[sel]
    ekr = np.interp(t[sel], tr, np.asarray(ref["ek"]))
    zr = np.interp(t[sel], tr, np.asarray(ref["enstrophy"]))
    out = {"ek_rel_max": float(np.max(np.abs(ek - ekr) / np.abs(ekr))),
           "enstrophy_rel_max": float(np.max(np.abs(z - zr) / np.abs(zr))),
           "samples": int(sel.sum())}
    tm, eps = _eps_series(rec["series"]["t"], rec["series"]["ek"])
    tmr, epsr = _eps_series(ref["t"], ref["ek"])
    s = (tm <= t_max + 1e-12) & (tm >= tmr[0]) & (tm <= tmr[-1])
    if s.sum() > 2:
        spec = load_reference()
        es = np.interp(tm[s], spec["t"], spec["eps"])
        er = np.interp(tm[s], tmr, epsr)
        out["eps_diff_l2_rel_spectral"] = float(math.sqrt(_trapezoid((eps[s] - er) ** 2, tm[s])
                                                          / _trapezoid(es ** 2, tm[s])))
    return out


def whole_run(quick: bool = False) -> dict:
    from fluidcraft.cuda import poisson3d as p3

    # n:policy:coef:tol[:flags], flags joined by "/": repeat (again, compared bitwise with the plain
    # run), fused (the fused predictor, compared bitwise with the plain run), extrap (extrapolated
    # warm start)
    specs = _env_list("FLUIDCRAFT_D2L_RUNS", ["256:adaptive:1:1e-4", "256:adaptive:1:1e-4:repeat",
                                          "256:adaptive:1:1e-3", "256:adaptive:1:1e-6", "256:fixed:0.25:1e-4",
                                          "128:adaptive:1:1e-4", "512:adaptive:1:1e-4"])
    t_end = float(os.environ.get("FLUIDCRAFT_D2L_TEND", str(T_END)))
    cycle = "f32"
    if quick:
        specs, t_end = ["64:adaptive:1:1e-4", "64:adaptive:1:1e-4:repeat"], 1.0
    out = {"case": "D2L", "t_end": t_end, "cycle": cycle, "runs": {}}
    hiers = {}
    hashes = {}
    ok = True
    for spec in specs:
        parts = spec.split(":")
        n, policy, coef, tol = int(parts[0]), parts[1], float(parts[2]), float(parts[3])
        flags = set(parts[4].split("/")) if len(parts) > 4 else set()
        repeat = "repeat" in flags
        warm = "extrapolate" if "extrap" in flags else "reference"
        fz = 1 if "fused" in flags else 0
        key = (f"n{n}_{policy}{coef:g}_tol{tol:g}" + ("_extrap" if warm == "extrapolate" else "")
               + ("_fused" if fz else "") + ("_repeat" if repeat else ""))
        try:
            if n not in hiers:
                h = 2.0 * np.pi / n
                hiers[n] = p3.hierarchy3d(tuple(np.ones((n, n, n)) for _ in range(3)), h, "window")
            rec = long_run(n, policy, coef, tol, cycle, t_end, hier=hiers[n], log=lambda s: print(s, flush=True),
                           fuse=fz, warm=warm)
            base = key.replace("_repeat", "").replace("_fused", "")
            if (repeat or "fused" in flags) and base in hashes:
                rec["repeat_of"] = base
                rec["repeat_bitwise"] = rec["state_sha256"] == hashes[base]
                ok &= rec["repeat_bitwise"]
            if not repeat and "fused" not in flags:
                hashes.setdefault(base, rec["state_sha256"])
            ok &= rec["finite"]
        except Exception as ex:
            import traceback
            rec = {"error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()}
            ok = False
        out["runs"][key] = rec
        m = rec.get("metrics") or {}
        print(key, {k: rec.get(k) for k in ("steps", "seconds", "ms_per_step", "cg_iterations_per_solve", "finite",
                                             "repeat_bitwise", "error")},
              {k: m.get(k) for k in ("eps_l2_error", "eps_peak", "t_peak", "ek_10_error",
                                     "numerical_dissipation_rel")}, flush=True)
        gc.collect()
    # tolerance scan: every run against the tightest tolerance of the same grid and step policy
    scan = {}
    for key, rec in out["runs"].items():
        if "series" not in rec or key.endswith("_repeat"):
            continue
        group = f"n{rec['n']}_{rec['policy']}{rec['coef']:g}"
        best = min((r for k, r in out["runs"].items() if "series" in r and not k.endswith("_repeat")
                    and f"n{r['n']}_{r['policy']}{r['coef']:g}" == group),
                   key=lambda r: (r["tol"], r.get("warm") != "reference"))
        if best is rec:
            continue
        c = compare_series(rec, best["series"])
        c["against_tol"] = best["tol"]
        scan[key] = c
    out["tolerance_scan"] = scan
    out["passed"] = bool(ok)
    return out


CASES = {"D2": run, "D2L": whole_run}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.periodic_step3d")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
