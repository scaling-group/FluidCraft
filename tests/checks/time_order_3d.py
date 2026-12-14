"""TORD: the time order of the 3D CUDA core with and without a fixed body.

Every case runs the device step (:class:`fluidcraft.cuda.step3d.Flow3D`, fixed step, fp64 V-cycle, CG tolerance 1e-10)
with four steps dt0, dt0/2, dt0/4, dt0/8 that all end at exactly the same time, and reports, per quantity, the
differences between successive steps, the observed orders log2(|d_k| / |d_k+1|) and the change per halving.

Cases (``python -m tests.checks.time_order_3d <case> --out <file>``):

* ``T0``: 3D Taylor-Green vortex, periodic 2 pi box, 64^3, nu = 0.01, t_end = 1;
* ``T1``: the channel of 3D-1Z without the cylinder, inflow factor sin^2(pi t / 2) (peak Um 2.25), from rest,
  n = 82 (D/h = 20), t_end = 0.5;
* ``T2``: the same with the cylinder (BDIM, half width 1 cell, no wall shift), n = 82;
* ``T3``: T2 at n = 164 (D/h = 40).

Addendum (wall-shift test): the same quantities with the existing wall shift
(``measure(..., wall_sigma=nu dt / h^2)``, measured again for every step size):

* ``T2S``: T2 with the shift, four steps;
* ``N05``, ``N05S``: T2 at nu / 2 without and with the shift, steps dt0 and dt0 / 2 only;
* ``N2``, ``N2S``: the same at 2 nu.

Three cheap tests (section 7):

* ``R2O``, ``R2OS``, ``R2R``, ``R2RS``, ``R2M``, ``R2MS``: the 2D reference step
  (:func:`fluidcraft.ref.boundary.make_bounded_immersed_step`) on the cylinder of B2 (paper grid, D/h = 20), the same
  ramp, peak Um 2.25, t_end 0.5 and four steps from 900 (sigma 0.022 to 0.0028, the ladder of T2); ``O``: the
  default corrector ``"once"``, ``R``: ``"remix"``, ``M``: ``"once"`` with the first moment off
  (:func:`fluidcraft.ref.bdim.scale_mu1` with 0); ``S``: with the wall shift of the table, per step size;
* ``T2X``: T2S with the shift times 1.45.
"""

from __future__ import annotations

import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.grid import Grid

TOL = 1e-10
MAXITER = 500
HALVINGS = 3                 # four steps: dt0, dt0/2, dt0/4, dt0/8
PROBE_X = (0.56, 0.60, 0.70)


def ramp(t):
    """sin^2(pi t / 2): zero value and slope at t = 0, 1 at t = 1."""
    return np.sin(0.5 * np.pi * np.asarray(t)) ** 2


# ------------------------------------------------------------------ cases

def tgv_setup(n: int = 64):
    grid = Grid.periodic_box(n, 3)
    x = grid.faces(0)
    y = grid.faces(1)
    u0 = (np.sin(x[0]) * np.cos(x[1]) * np.cos(x[2]), -np.cos(y[0]) * np.sin(y[1]) * np.cos(y[2]),
          np.zeros(grid.shape))
    h = grid.h
    probes = {"u0@(pi/2,pi/2,pi/4)": (0, int(round((math.pi / 2) / h)), int(round((math.pi / 2) / h - 0.5)),
                                      int(round((math.pi / 4) / h - 0.5)))}
    return {"grid": grid, "bc": (None, None, None), "nu": 0.01, "t_end": 1.0, "n0": 40, "u0": u0, "imm": None,
            "factor": None, "probes": probes, "masks": None}


def channel_setup(n: int, body: bool, shift: bool = False, nu: float | None = None, halvings: int = HALVINGS,
                  shift_factor: float = 1.0):
    from fluidcraft.cases.flows import schaefer_turek_3d_1z, schaefer_turek_3d_3z

    grid = schaefer_turek_3d_1z.make_grid(n)
    h = grid.h
    bc = schaefer_turek_3d_3z.boundary_conditions(h)
    per_unit = int(math.ceil(min(schaefer_turek_3d_1z.SIGMA_MAX * h * h / schaefer_turek_3d_1z.NU, schaefer_turek_3d_1z.CFL * h / schaefer_turek_3d_3z.UM) ** -1 - 1e-9))
    t_end = 0.5
    n0 = int(round(per_unit * t_end))
    imm = measure(grid, schaefer_turek_3d_1z.cylinder_sdf, schaefer_turek_3d_1z.at_rest, schaefer_turek_3d_1z.EPS_CELLS, None) if body and not shift else None
    g = grid.ghost
    probes = {}
    j = g[1] + int(math.floor(schaefer_turek_3d_1z.CENTRE[1] / h))
    k = g[2] + int(math.floor(0.5 * schaefer_turek_3d_1z.H / h))
    for x in PROBE_X:
        probes[f"u0@x={x}"] = (0, g[0] + int(round(x / h)), j, k)
    masks = []
    for d in range(3):
        dist = np.asarray(schaefer_turek_3d_1z.cylinder_sdf(grid.faces(d))[0])
        flux = grid.face_mask(d)
        masks.append({"all": flux, "band": flux & (np.abs(dist) <= 2.0 * h), "far": flux & (dist > 5.0 * h)})
    return {"grid": grid, "bc": bc, "nu": schaefer_turek_3d_1z.NU if nu is None else nu, "t_end": t_end, "n0": n0, "u0": None,
            "imm": imm, "factor": ramp, "probes": probes, "masks": masks, "body": body, "shift": shift,
            "halvings": halvings, "shift_factor": shift_factor}


# ------------------------------------------------------------------ runs

def _orders(values):
    """Differences, orders and changes per halving of a sequence over the halvings."""
    d = [values[k] - values[k + 1] for k in range(len(values) - 1)]
    p = [math.log2(abs(d[k]) / abs(d[k + 1])) if d[k + 1] != 0 and d[k] != 0 else float("nan")
         for k in range(len(d) - 1)]
    return d, p


def run_case(cfg: dict, label: str) -> dict:
    from fluidcraft.cuda import step3d as c3
    from tests.checks import bounded_step3d

    grid, bc, nu, t_end, n0 = (cfg[k] for k in ("grid", "bc", "nu", "t_end", "n0"))
    from fluidcraft.cases.flows import schaefer_turek_3d_1z

    shift = cfg.get("shift", False)
    imm = cfg["imm"]
    forces = None
    vol = grid.h ** 3
    if imm is not None:
        own, box, fw, vol = bounded_step3d.xc_force_setup(grid, imm)
        forces = (own, box, fw)
    u_prev = None
    rows = []
    field_d = {}
    for m in range(cfg.get("halvings", HALVINGS) + 1):
        nsteps = n0 * 2 ** m
        dt = t_end / nsteps
        if shift:                                       # the wall shift depends on sigma, so on the step size
            sigma = nu * dt / grid.h ** 2
            factor = cfg.get("shift_factor", 1.0)
            if factor == 1.0:
                imm = measure(grid, schaefer_turek_3d_1z.cylinder_sdf, schaefer_turek_3d_1z.at_rest, schaefer_turek_3d_1z.EPS_CELLS, sigma)
            else:                                       # the table's shift times factor (test 3, section 7)
                imm = measure(grid, _shifted(schaefer_turek_3d_1z.cylinder_sdf, factor * _offset(sigma) * grid.h), schaefer_turek_3d_1z.at_rest,
                              schaefer_turek_3d_1z.EPS_CELLS, None)
            own, box, fw, vol = bounded_step3d.xc_force_setup(grid, imm)
            forces = (own, box, fw)
        kw = dict(convection=None, tol=TOL, maxiter=MAXITER, mg_dtype=np.float64, outflow="weighted", imm=imm,
                  forces=forces, hist_cap=max(nsteps, 2))
        if cfg["factor"] is not None:
            kw.update(inflow_factor=cfg["factor"], factor_steps=nsteps)
        core = c3.Flow3D(grid, nu, dt, bc, **kw)
        if cfg["u0"] is not None:
            u0 = cfg["u0"]
        else:
            u0 = tuple(np.zeros(grid.shape) for _ in range(3))
            u0 = tuple(np.asarray(a) for a in bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u0), 0.0))
        core.set_state(u0, None, 0.0, 0)
        w = time.time()
        core.advance(nsteps)
        secs = time.time() - w
        u, phi = core.state()
        h = core.history(nsteps)
        its = np.concatenate([h["iters1"], h["iters2"]])
        row = {"steps": nsteps, "dt": dt, "seconds": secs, "t_end": float(core.time_state()["t"]),
               "iters_max": int(its.max()), "iters_mean": float(its.mean()), "hits": int(np.sum(its >= MAXITER)),
               "finite": bool(all(np.all(np.isfinite(c)) for c in u))}
        if shift:
            from fluidcraft.ref.bdim import wall_offset_cells
            row["sigma"] = sigma
            row["wall_shift_cells"] = cfg.get("shift_factor", 1.0) * wall_offset_cells(sigma, schaefer_turek_3d_1z.EPS_CELLS)
        for name, (c, i, j, k) in cfg["probes"].items():
            row[name] = float(u[c][i, j, k])
        if forces is not None:
            cd, _ = bounded_step3d.device_coefficients(core.force_history(nsteps), vol, dt)
            tt = (np.arange(nsteps) + 0.5) * dt             # each step's force is centred in the step
            win = tt >= 0.25
            row["J_cd_[0.25,0.5]"] = float(np.sum(cd[win]) * dt)
            row["cd_end"] = float(1.5 * cd[-1] - 0.5 * cd[-2])
        if u_prev is not None:
            regions = ("all", "band", "far") if cfg["masks"] is not None else ("all",)
            for r in regions:
                num = den = 0.0
                cnt = 0
                for d in range(3):
                    msk = np.ones(grid.shape, bool) if cfg["masks"] is None else cfg["masks"][d][r]
                    num += float(np.sum((u[d][msk] - u_prev[d][msk]) ** 2))
                    den += float(np.sum(u[d][msk] ** 2))
                    cnt += int(msk.sum())
                field_d.setdefault(r, []).append({"rms_diff": math.sqrt(num / max(cnt, 1)),
                                                  "rel_diff": math.sqrt(num / den) if den > 0 else float("nan")})
        u_prev = u
        rows.append(row)
        print(label, nsteps, row["seconds"], row["hits"], flush=True)
    out = {"case": label, "grid": list(grid.shape), "h": grid.h, "nu": nu, "t_end": t_end, "shift": shift,
           "runs": rows,
           "orders": {}, "fields": {}}
    keys = [k for k in rows[0] if k.startswith("u0@") or k.startswith("J_") or k == "cd_end"]
    for key in keys:
        vals = [r[key] for r in rows]
        d, p = _orders(vals)
        out["orders"][key] = {"values": vals, "diffs": d, "orders": p,
                              "change_per_halving": [abs(x) / abs(vals[-1]) if vals[-1] != 0 else float("nan")
                                                     for x in d]}
    for r, lst in field_d.items():
        rms = [x["rms_diff"] for x in lst]
        p = [math.log2(rms[k] / rms[k + 1]) if rms[k + 1] > 0 else float("nan") for k in range(len(rms) - 1)]
        out["fields"][r] = {"rms_diff": rms, "rel_diff": [x["rel_diff"] for x in lst], "orders": p}
    out["clean"] = bool(all(r["hits"] == 0 and r["finite"] for r in rows))
    return out


def case_T0(quick=False):
    return run_case(tgv_setup(64), "T0")


def case_T1(quick=False):
    return run_case(channel_setup(82, False), "T1")


def case_T2(quick=False):
    return run_case(channel_setup(82, True), "T2")


def case_T3(quick=False):
    return run_case(channel_setup(164, True), "T3")


def _offset(sigma):
    from fluidcraft.ref.bdim import wall_offset_cells
    return wall_offset_cells(sigma, 1.0)


def _shifted(sdf, shift):
    """``sdf`` with the distance plus ``shift`` (negative: the body grows), as measure(..., wall_sigma) does."""
    def out(points):
        dist, normal = sdf(points)
        return dist + shift, normal
    return out


# ------------------------------------------------------------------ 2D reference step (section 7)

def run_2d(label: str, variant: str, shift: bool, um: float = 2.25, t_end: float = 0.5, n0: int = 900) -> dict:
    """The 2D reference analogue of T2 / T2S: ``variant`` "once", "remix" or "mu1off"."""
    from fluidcraft.ref import bdim, ops
    from fluidcraft.ref.boundary import make_bounded_immersed_step, make_fill, poisson_weights
    from fluidcraft.ref.poisson import make_preconditioner
    from fluidcraft.cases.flows import schaefer_turek_2d

    grid = schaefer_turek_2d.make_grid(0, "paper")
    h = grid.h
    nu = schaefer_turek_2d.NU
    bc = schaefer_turek_2d.boundary_conditions(um)
    fill = make_fill(grid, bc)
    g = grid.ghost
    jc = g[1] + int(math.floor(schaefer_turek_2d.CENTRE[1] / h))
    probes = {f"u0@x={x:.2f}": (0, g[0] + int(round(x / h)), jc) for x in (0.26, 0.30, 0.40)}
    masks = []
    for d in range(2):
        dist = np.asarray(schaefer_turek_2d.cylinder_sdf(grid.faces(d))[0])
        flux = grid.face_mask(d)
        masks.append({"all": flux, "band": flux & (np.abs(dist) <= 2.0 * h), "far": flux & (dist > 5.0 * h)})
    own_f = [jnp.asarray(schaefer_turek_2d.cylinder_sdf(grid.faces(d))[0] < schaefer_turek_2d.OWN_MARGIN, dtype=jnp.float64) for d in range(2)]
    own_c = jnp.asarray(schaefer_turek_2d.cylinder_sdf(grid.centres())[0] < schaefer_turek_2d.OWN_MARGIN, dtype=jnp.float64)
    vol = h * h
    scale = 2.0 / (schaefer_turek_2d.RHO * (2.0 * um / 3.0) ** 2 * schaefer_turek_2d.DIAMETER)   # peak Ubar: a constant scale

    rows, field_d, u_prev = [], {}, None
    for m in range(HALVINGS + 1):
        nsteps = n0 * 2 ** m
        dt = t_end / nsteps
        sigma = nu * dt / h ** 2
        imm = measure(grid, schaefer_turek_2d.cylinder_sdf, schaefer_turek_2d.at_rest, schaefer_turek_2d.EPS_CELLS, sigma if shift else None)
        if variant == "mu1off":
            imm = bdim.scale_mu1(imm, 0.0)
        step = make_bounded_immersed_step(grid, nu, dt, bc, tol=TOL, maxiter=MAXITER, outflow="weighted",
                                          corrector="remix" if variant == "remix" else "once",
                                          inflow_factor=lambda t: jnp.sin(0.5 * jnp.pi * t) ** 2)
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def pressure_part(phi, mu=mu):
            out = []
            for j in range(2):
                flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(2))
                out.append(vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
            return jnp.stack(out)

        def impulse(f, mixed, phi):
            mix_part = jnp.stack([vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j])) for j in range(2)])
            return mix_part + pressure_part(phi)

        def body(carry, k, step=step, imm=imm, precond=precond, dt=dt):
            u, phi = carry
            u, phi, st = step(u, phi, imm, precond, k * dt)
            q = 0.5 * impulse(st["f1"], st["mixed1"], st["phi1"]) + impulse(st["w"], st["mixed2"], st["phi2"])
            return (u, phi), (-schaefer_turek_2d.RHO * q[0] / dt * scale, st["iterations"])

        u0 = fill(tuple(jnp.zeros(grid.shape) for _ in range(2)), 0.0)

        def march(u0, body=body, nsteps=nsteps):
            return jax.lax.scan(body, (u0, jnp.zeros(grid.shape)), jnp.arange(nsteps, dtype=jnp.float64))

        w = time.time()
        (u, _), (cd, its) = jax.block_until_ready(jax.jit(march)(u0))
        secs = time.time() - w
        u = tuple(np.asarray(c) for c in u)
        cd, its = np.asarray(cd), np.asarray(its)
        tt = (np.arange(nsteps) + 0.5) * dt
        row = {"steps": nsteps, "dt": dt, "sigma": sigma, "seconds": secs, "t_end": float(nsteps * dt),
               "iters_max": int(its.max()), "iters_mean": float(its.mean()), "hits": int(np.sum(its >= MAXITER)),
               "finite": bool(all(np.all(np.isfinite(c)) for c in u) and np.all(np.isfinite(cd))),
               "J_cd_[0.25,0.5]": float(np.sum(cd[tt >= 0.25]) * dt), "cd_end": float(1.5 * cd[-1] - 0.5 * cd[-2])}
        if shift:
            row["wall_shift_cells"] = _offset(sigma)
        for name, (c, i, j) in probes.items():
            row[name] = float(u[c][i, j])
        if u_prev is not None:
            for r in ("all", "band", "far"):
                num = den = 0.0
                cnt = 0
                for d in range(2):
                    msk = masks[d][r]
                    num += float(np.sum((u[d][msk] - u_prev[d][msk]) ** 2))
                    den += float(np.sum(u[d][msk] ** 2))
                    cnt += int(msk.sum())
                field_d.setdefault(r, []).append({"rms_diff": math.sqrt(num / max(cnt, 1)),
                                                  "rel_diff": math.sqrt(num / den) if den > 0 else float("nan")})
        u_prev = u
        rows.append(row)
        print(label, nsteps, round(secs, 1), row["hits"], row["cd_end"], flush=True)
    out = {"case": label, "variant": variant, "shift": shift, "grid": list(grid.shape), "h": h, "nu": nu,
           "t_end": t_end, "runs": rows, "orders": {}, "fields": {}}
    for key in [k for k in rows[0] if k.startswith("u0@") or k.startswith("J_") or k == "cd_end"]:
        vals = [r[key] for r in rows]
        d, p = _orders(vals)
        out["orders"][key] = {"values": vals, "diffs": d, "orders": p,
                              "change_per_halving": [abs(x) / abs(vals[-1]) for x in d]}
    for r, lst in field_d.items():
        rms = [x["rms_diff"] for x in lst]
        out["fields"][r] = {"rms_diff": rms, "rel_diff": [x["rel_diff"] for x in lst],
                            "orders": [math.log2(rms[k] / rms[k + 1]) if rms[k + 1] > 0 else float("nan")
                                       for k in range(len(rms) - 1)]}
    out["clean"] = bool(all(r["hits"] == 0 and r["finite"] for r in rows))
    return out


def _addendum(label, **kw):
    return lambda quick=False: run_case(channel_setup(82, True, **kw), label)


CASES = {"T0": case_T0, "T1": case_T1, "T2": case_T2, "T3": case_T3,
         "T2S": _addendum("T2S", shift=True),
         "N05": _addendum("N05", nu=5e-4, halvings=1), "N05S": _addendum("N05S", shift=True, nu=5e-4, halvings=1),
         "N2": _addendum("N2", nu=2e-3, halvings=1), "N2S": _addendum("N2S", shift=True, nu=2e-3, halvings=1),
         "T2X": _addendum("T2X", shift=True, shift_factor=1.45)}


def _case_2d(name, variant, shift):
    return lambda quick=False: run_2d(name, variant, shift)


for _v, _c in (("once", "O"), ("remix", "R"), ("mu1off", "M")):
    for _s in (False, True):
        CASES["R2" + _c + ("S" if _s else "")] = _case_2d("R2" + _c + ("S" if _s else ""), _v, _s)


def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    ap = argparse.ArgumentParser(prog="tests.checks.time_order_3d")
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = CASES[args.case]()
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v.get("orders") for k, v in res["orders"].items()}))
    print(json.dumps({k: v["orders"] for k, v in res["fields"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
