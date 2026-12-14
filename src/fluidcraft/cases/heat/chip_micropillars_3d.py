"""chip_micropillars_3d.run: water through the micropillar array of TSMC's silicon-integrated micro-cooler, a strip of one cooling
compartment of a data-centre class die.

The object is the device of Lien et al., IEEE ECTC 2024 (IMC-Si: a 25.2 x 32.2 mm die cooled directly on its silicon
in nine compartments, 40 C water, 1 490 W at 3.6 LPM for a rise of 60 C to the hottest junction), on the way to the
CoWoS package of Lien et al., ECTC 2025 (four 13.0 x 25.9 mm logic dies beside eight HBM stacks, 3.4 kW). The array
is :mod:`fluidcraft.cases.common.micropillars_3d`'s; what the papers do not state (the pitches, the egg's outline, the gap below the
lid, the compartment's inlet and outlet) is set there and here.

The box is a strip of the compartment along the flow, periodic across it: the water enters as a sheet over the
whole height at x = 0 (the compartment's inlet side), passes the rows of pillars and leaves at the other end. The
heat enters the bottom face under the array only (every row's own pitch; the bare lengths before and after the
rows, which the box needs and the device does not have, are not heated: an earlier trial heated them too and its
hottest place was there). The flow does not become steady (every pillar sheds), so the temperature is stepped
together with the flow and the results are time means after a spin-up, taken over the heated part.

Units: lengths in the pillar's width (220 um), velocities in the mean speed of the sheet.

The case ``chip_micropillars_3d.run`` (:func:`run_h11`, one grid by :func:`run`). ``FLUIDCRAFT_MICROPILLARS_GRIDS`` (cells per 6.25 um, "+" between; default "1": 35 cells across a
pillar), ``FLUIDCRAFT_MICROPILLARS_ROWS`` (rows of pillars along the flow, default 12; a compartment has about 24),
``FLUIDCRAFT_MICROPILLARS_LPM`` (the die's flow, default 3.6), ``FLUIDCRAFT_MICROPILLARS_BUDGET`` (seconds per grid), ``FLUIDCRAFT_MICROPILLARS_DIR``
(output and checkpoints; resumes), ``FLUIDCRAFT_MICROPILLARS_FRAMES=1`` (planes of the last flow-through time, for a film).
"""

from __future__ import annotations

import json
import os
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft import capacity
from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import boundary as bd
from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as _conv
from fluidcraft.cases.common import coldplate_3d
from fluidcraft.geometry import voxels3d as cell_geometry
from fluidcraft.cases.common import micropillars_3d as geo
from fluidcraft.cases.common.peak_velocity_3d import peak_velocity

W_UM = geo.PILLAR_W                               # the unit of length
RHO, MU, CP, K_F = 992.2, 6.53e-4, 4179.0, 0.631  # water at 40 C
K_SI, RC_SI = 130.0, 2329.0 * 705.0               # silicon near 80 C
PR = MU * CP / K_F
T_IN = 40.0
FLUX = 2.3e6                                      # W/m^2: their uniform power density at 3.6 LPM
COMPARTMENTS, WIDTH_UM = 9, 7900.0                # the die's flow is shared by nine compartments, each this wide
Q_REF = 1e6
COURANT, U_PEAK = 0.25, 3.5
BLOWN = 6.0
SPIN, MEAN = 2.0, 3.0                             # flow-through times before and during the time means
SYNC = 32                                         # steps between two hand-overs of the velocity to the temperature
FRAME_EVERY, FILM = 2, 1.0                        # hand-overs between two frames (times n); flow-through times filmed
X_SIZES = (512, 1024, 2048, 4096)
THEIRS = {"flow_lpm": 3.6, "power_w": 1490.0, "flux_w_mm2": 2.3, "rise_to_hottest_junction_k": 60.0,
          "pumping_w_at_5p1_lpm": 5.0}


def layout(n: int, rows: int):
    """``(h_um, cells, ghost, x_first)``: ``n`` cells per 6.25 um; two pillar pitches across (periodic); along the
    flow the smallest stored size that holds an entry length of three pillar widths, the rows, and an exit length of
    five."""
    h = 6.25 / n
    need = 3.0 * W_UM + geo.NOSE + (rows - 1) * geo.PITCH_X + geo.TAIL + 5.0 * W_UM
    sx = next(s for s in X_SIZES if (s - 4) * h >= need)
    cells = (sx - 4, int(round(geo.Y_TOP / h)), int(round(2.0 * geo.PITCH_Z / h)))
    sy = next(s for s in (64, 96, 128, 192, 256) if s >= cells[1] + 4 and (s - cells[1]) % 2 == 0)
    for s in (sx, sy, cells[2]):
        if not coldplate_3d.coarsens_evenly(s):
            raise ValueError(f"a stored size of {s} does not coarsen evenly")
    return h, cells, (2, (sy - cells[1]) // 2, 0), 3.0 * W_UM + geo.NOSE


def design(lpm: float = 3.6) -> dict:
    flow = lpm / 6e4 / COMPARTMENTS                  # m^3/s through one compartment
    sheet = flow / (WIDTH_UM * 1e-6) / ((geo.PILLAR_H + geo.GAP) * 1e-6)
    return {"lpm": lpm, "compartment_flow_m3s": flow, "sheet_speed": sheet,
            "re_pillar": sheet * W_UM * 1e-6 * RHO / MU,
            "flux_w_m2": FLUX, "rest_of_base_k": FLUX * geo.BASE_REST * 1e-6 / K_SI}


def heated(rows: int, x_first: float) -> tuple:
    """The heated part of the bottom face along the flow (um): every row's own pitch, ``rows x PITCH_X`` long."""
    lo = x_first - geo.NOSE - 0.5 * (geo.PITCH_X - geo.PILLAR_L)
    return lo, lo + rows * geo.PITCH_X


def configure(n: int, rows: int, lpm: float = 3.6, cs_scale: float = coldplate_3d.CS_SCALE) -> dict:
    from fluidcraft.ref.bdim import measure

    h_um, cells, ghost, x_first = layout(n, rows)
    s = W_UM
    grid = Grid.bounded(cells, h_um / s, periodic=(False, False, True), ghost=ghost)
    sdf = cell_geometry.node_sdf(geo.node_distance(h_um, cells, ghost, rows, x_first), grid.h, ghost)
    des = design(lpm)
    re = des["re_pillar"]
    nu = 1.0 / re
    kappa_f = 1.0 / (re * PR)
    dt = COURANT * grid.h / U_PEAK
    sigma = nu * dt / grid.h ** 2
    hn = grid.h

    def inflow(points):
        y = np.asarray(points[1], dtype=np.float64)
        ux = coldplate_3d._overlap(y, geo.BASE / s, np.inf, hn)
        ux = np.broadcast_to(ux, np.broadcast_shapes(np.shape(points[0]), np.shape(ux)))
        return (ux, np.zeros_like(ux), np.zeros_like(ux))

    fbc = ((bd.Side("inflow", inflow), bd.Side("outflow", speed=1.0)), (bd.Side("wall"), bd.Side("wall")), None)

    def at_rest(points):
        return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)

    imm = measure(grid, sdf, at_rest, 1.0, sigma)

    def fluid_part(points):
        return np.asarray(sdf(points)[0]) > 0.0

    lo, hi = heated(rows, x_first)

    def flux(points):                            # the share of each cell's face that lies in the heated part
        return kappa_f * FLUX / Q_REF * coldplate_3d._overlap(np.asarray(points[0], dtype=np.float64), lo / s, hi / s, hn)

    tbc = ((heat.Side("dirichlet", 0.0, where=fluid_part), heat.Side("outflow")),
           (heat.Side("flux", flux), heat.Side("flux", 0.0)), None)
    th = conjugate_heat.coefficients(grid, tbc, sdf, kf=kappa_f, ks=kappa_f * K_SI / K_F, cf=1.0,
                                cs=cs_scale * RC_SI / (RHO * CP))
    fluid = (np.asarray(sdf(grid.centres())[0]) > 0.0) & np.asarray(grid.cell_mask())
    lz = cells[2] * h_um * 1e-6
    xc = (np.arange(cells[0]) + 0.5) * h_um
    hot = (xc - 0.5 * h_um >= lo - 1e-9) & (xc + 0.5 * h_um <= hi + 1e-9)    # cells wholly in the heated part
    des.update({"rows": rows, "x_first_um": x_first, "box_um": [cells[0] * h_um, geo.Y_TOP, cells[2] * h_um],
                "heated_um": [lo, hi],
                "strip_flow_m3s": des["sheet_speed"] * (geo.PILLAR_H + geo.GAP) * 1e-6 * lz,
                "strip_power_w": FLUX * (hi - lo) * 1e-6 * lz})
    des["rise_balance_k"] = des["strip_power_w"] / (RHO * CP * des["strip_flow_m3s"])
    return {"n": n, "grid": grid, "fbc": fbc, "tbc": tbc, "th": th, "sdf": sdf, "imm": imm, "nu": nu,
            "kappa_f": kappa_f, "dt": dt, "sigma": sigma, "h_um": h_um, "re": re, "pr": PR,
            "u_ref": des["sheet_speed"], "t_scale": Q_REF * s * 1e-6 / K_F, "design": des, "fluid": fluid,
            "hot": hot}


def injected_heat(cfg) -> dict:
    grid = cfg["grid"]
    to_w = grid.h ** 3 / cfg["kappa_f"] * Q_REF * (W_UM * 1e-6) ** 2
    total = float(np.sum(np.asarray(cfg["th"].source))) * to_w
    exact = cfg["design"]["strip_power_w"]
    return {"total_w": total, "exact_w": exact, "rel": total / exact - 1.0}


def face_rise(cfg, t) -> np.ndarray:
    """The temperature rise above the inlet (K) on the box's bottom face (100 um below the pillars' feet), ``[ix, iz]``."""
    grid = cfg["grid"]
    g, n = grid.ghost, grid.cells
    first = np.asarray(t)[g[0]:g[0] + n[0], g[1], g[2]:g[2] + n[2]] * cfg["t_scale"]
    return first + cfg.get("face_flux", FLUX) * 0.5 * cfg["h_um"] * 1e-6 / K_SI


def outlet(cfg, t, u0) -> dict:
    grid = cfg["grid"]
    g, n = grid.ghost, grid.cells
    xo = g[0] + n[0] - 1
    inner = np.asarray(grid.cell_mask())[xo]
    flux = np.where(inner, np.asarray(u0)[xo + 1], 0.0)
    q = float(np.sum(flux)) * grid.h ** 2 * (W_UM * 1e-6) ** 2 * cfg["u_ref"]
    return {"flow_m3s": q, "out_bulk_rise": float(np.sum(flux * np.asarray(t)[xo]) / np.sum(flux)) * cfg["t_scale"]}


def run(n: int, rows: int, lpm: float, budget: float, out_dir: str, cfg=None, tag=None, filming=None) -> dict:
    """The flow from rest and the temperature with it, the velocity handed to the temperature every SYNC steps: SPIN
    flow-through times of spin-up, then time means over MEAN more. A record is an eighth of a flow-through time. At
    every fourth hand-over the speed is watched (a flow that blows up ends the run with an error) and, while the means
    are taken, the pressure drop, the heated face and the outlet are sampled. Resumable: a checkpoint every second
    record. ``FLUIDCRAFT_MICROPILLARS_FRAMES=1`` keeps planes of the last flow-through time for a film. Another case with the
    same kind of configuration (H12) passes its own ``cfg`` and ``tag``; ``filming`` overrides the variable."""
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cuda import heat3d as h3d

    cfg = configure(n, rows, lpm) if cfg is None else cfg
    grid = cfg["grid"]
    g, nc = grid.ghost, grid.cells
    des = cfg["design"]
    heat_in = injected_heat(cfg)
    fluid, hot = cfg["fluid"], cfg["hot"]
    too_fast = cfg.get("blown", BLOWN * U_PEAK)
    through = nc[0] * grid.h                     # the box's length over the sheet's speed
    chunk = max(SYNC, int(round(0.125 * through / cfg["dt"] / SYNC)) * SYNC)
    filming = os.environ.get("FLUIDCRAFT_MICROPILLARS_FRAMES", "0") == "1" if filming is None else bool(filming)
    every, film_from = FRAME_EVERY * n, (SPIN + MEAN - FILM) * through
    print("H11 config", {k: cfg[k] for k in ("n", "h_um", "dt", "sigma", "re", "u_ref", "t_scale")}, grid.shape,
          heat_in, des, {"through": through, "chunk": chunk, "filming": filming}, flush=True)
    tag = f"h11_n{n}_r{rows}" if tag is None else tag
    ckpt = os.path.join(out_dir, tag + "_ckpt.npz")
    hist_path = os.path.join(out_dir, tag + "_history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else {"records": [], "jobs": []}
    hist["jobs"].append({"host": socket.gethostname(), "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "pid": os.getpid()})
    core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["fbc"], convection="quick", outflow="weighted",
                     imm=cfg["imm"], cg_mode="compute", buffers="staged")
    if os.path.exists(ckpt):
        z = dict(np.load(ckpt))
        core.set_state((z["u0"], z["u1"], z["u2"]), z["phi"], float(z["t"]), int(z["step"]))
        t0, sums, count = z["T"], z["sum_face"], int(z["count"])
        series = [[float(v) for v in r] for r in z["series"]]
        hist["records"] = hist["records"][:int(z["records"])]
    else:
        zero = jnp.zeros(grid.shape)
        core.set_state(tuple(np.asarray(a) for a in bd.make_fill(grid, cfg["fbc"])((zero, zero, zero))))
        t0, sums, count, series = np.zeros(grid.shape), np.zeros((nc[0], nc[2])), 0, []
    u = tuple(np.asarray(a) for a in core.state()[0])
    temp = h3d.Heat3D(grid, cfg["tbc"], cfg["th"], cfg["dt"], velocity=u, scheme="limited", tol=1e-9)
    temp.set_state(t0)
    tic = time.perf_counter()
    i0, i1 = g[0], g[0] + nc[0] - 1
    to_pa = RHO * cfg["u_ref"] ** 2
    gsl = tuple(slice(a, a + b) for a, b in zip(g, nc))
    j_mid = g[1] + int(round(cfg.get("mid_um", geo.BASE + 0.5 * geo.PILLAR_H) / cfg["h_um"]))
    k_mid = g[2] + cfg.get("k_side", nc[2] // 4)

    def planes(uu, tt, kind=np.float32):
        """A cut at mid height of the pillars (top view) and a vertical cut through a line of pillars, m/s and K."""
        return {"ux_mid": (np.asarray(uu[0])[gsl[0], j_mid, gsl[2]] * cfg["u_ref"]).astype(kind),
                "uz_mid": (np.asarray(uu[2])[gsl[0], j_mid, gsl[2]] * cfg["u_ref"]).astype(kind),
                "T_mid": (np.asarray(tt)[gsl[0], j_mid, gsl[2]] * cfg["t_scale"]).astype(kind),
                "ux_side": (np.asarray(uu[0])[gsl[0], gsl[1], k_mid] * cfg["u_ref"]).astype(kind),
                "T_side": (np.asarray(tt)[gsl[0], gsl[1], k_mid] * cfg["t_scale"]).astype(kind)}

    def save(uu, phi, ts, tt):
        coldplate_3d._save(ckpt, u0=uu[0], u1=uu[1], u2=uu[2], phi=phi, t=ts["t"], step=ts["step"], T=tt, sum_face=sums,
                 count=count, series=np.asarray(series).reshape(-1, 5), records=len(hist["records"]))
        json.dump(hist, open(hist_path, "w"), **dump)

    dump = dict(indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))
    blown, done_all = None, False
    while time.perf_counter() - tic < budget:
        ta = time.perf_counter()
        seen, shots, spent = [], [], np.zeros(3)
        for k in range(chunk // SYNC):
            c0 = time.perf_counter()
            core.advance(SYNC)
            c1 = time.perf_counter()
            u = tuple(np.asarray(a) for a in core.state()[0])
            temp.set_velocity(u)
            c2 = time.perf_counter()
            temp.step(SYNC)
            spent += (c1 - c0, c2 - c1, time.perf_counter() - c2)
            now = core.time_state()["t"]
            watch = k % 4 == 3
            shoot = filming and now >= film_from and k % every == every - 1
            if watch or shoot:
                tt = temp.state()
            if shoot:
                shots.append((now, planes(u, tt, np.float16)))
            if watch:
                w = peak_velocity(cfg, u)
                if not np.isfinite(w["speed"]) or w["speed"] > too_fast:
                    blown = w
                    break
                st = core.stages()
                p = 0.5 * st["phi1"] + st["phi2"]
                seen.append((float(p[i0][fluid[i0]].mean()) - float(p[i1][fluid[i1]].mean())) / cfg["dt"] * to_pa)
                if now >= SPIN * through:
                    face = face_rise(cfg, tt)
                    sums += face
                    count += 1
                    series.append([now, seen[-1], float(face[hot].mean()), float(face[hot].max()),
                                   outlet(cfg, tt, u[0])["out_bulk_rise"]])
        if blown is not None:
            hist["blown"] = blown
            print("H11 blew up", n, blown, flush=True)
            break
        adv = time.perf_counter() - ta
        ts = core.time_state()
        tt = temp.state()
        face = face_rise(cfg, tt)
        hc = core.history(chunk)
        its = np.concatenate([hc["iters1"], hc["iters2"]])
        row = {"t": ts["t"], "flow_throughs": ts["t"] / through, "dp_pa": float(np.mean(seen)),
               "dp_spread": float((max(seen) - min(seen)) / abs(np.mean(seen))), "fastest": peak_velocity(cfg, u),
               "face_hot_max": float(face[hot].max()), "face_hot_mean": float(face[hot].mean()),
               "face_all_max": float(face.max()), "averaging": bool(ts["t"] >= SPIN * through), "samples": count,
               "iters_chunk": {"max": int(its.max()), "mean": float(its.mean())},
               "heat_iters": [int(x) for x in temp.history()[-1][[0, 3]]],
               "wall_s": time.perf_counter() - tic, "steps": chunk, "ms_per_step": 1e3 * adv / chunk,
               "ms_flow_copy_heat": [float(v) for v in 1e3 * spent / chunk],
               "fallbacks": len(core.fallbacks), "accepted_stops": len(core.cg.events)}
        row.update(outlet(cfg, tt, u[0]))
        hist["records"].append(row)
        print("H11", n, row, flush=True)
        if shots:
            np.savez(os.path.join(out_dir, f"{tag}_frames_{len(hist['records']):04d}.npz"),
                     t=np.asarray([s[0] for s in shots]), h_um=cfg["h_um"],
                     **{key: np.stack([s[1][key] for s in shots]) for key in shots[0][1]})
        if ts["t"] >= (SPIN + MEAN) * through:
            done_all = True
            break
        if len(hist["records"]) % 2 == 0:
            save(*core.state(), ts, tt)
    if blown is not None:
        json.dump(hist, open(hist_path, "w"), **dump)
        return {"n": n, "rows": rows, "error": "the flow blew up", "blown": blown, "design": des,
                "records": hist["records"][-6:]}
    uu, phi = core.state()
    ts = core.time_state()
    tt = temp.state()
    snap = planes(uu, tt)
    snap.update({"fluid_mid": fluid[gsl[0], j_mid, gsl[2]], "fluid_side": fluid[gsl[0], gsl[1], k_mid],
                 "face_now": face_rise(cfg, tt).astype(np.float32), "hot": hot, "h_um": cfg["h_um"], "t_in": T_IN})
    if not done_all:
        save(uu, phi, ts, tt)
        np.savez(os.path.join(out_dir, tag + "_snapshot.npz"), **snap)
        return {"n": n, "rows": rows, "resume": True, "flow_throughs": ts["t"] / through, "design": des,
                "theirs": THEIRS, "injected": heat_in, "records": hist["records"][-6:]}
    mean_face = sums / max(count, 1)
    ser = np.asarray(series).reshape(-1, 5)       # time, pressure drop, heated face's mean and maximum, outlet
    half = len(ser) // 2
    final = {"face_max": float(mean_face[hot].max()), "face_mean": float(mean_face[hot].mean()),
             "face_along_flow": mean_face.mean(axis=1)[::8 * n].tolist(),
             "junction_max_estimate": float(mean_face[hot].max()) + des["rest_of_base_k"],
             "dp_pa": float(ser[:, 1].mean()), "dp_rms_rel": float(ser[:, 1].std() / abs(ser[:, 1].mean())),
             "halves": {"dp_pa": [float(ser[:half, 1].mean()), float(ser[half:, 1].mean())],
                        "face_mean": [float(ser[:half, 2].mean()), float(ser[half:, 2].mean())]},
             "out_bulk_rise": float(ser[:, 4].mean()), "out_balance_rise": des["rise_balance_k"],
             "samples": int(len(ser)), "flow_m3s": outlet(cfg, tt, np.asarray(uu[0]))["flow_m3s"],
             "pumping_w_per_compartment": float(ser[:, 1].mean()) * des["compartment_flow_m3s"]}
    np.savez(os.path.join(out_dir, tag + "_fields.npz"), mean_face=mean_face.astype(np.float32), **snap)
    np.savez(os.path.join(out_dir, tag + "_volume.npz"), h_um=cfg["h_um"], u_ref=cfg["u_ref"], t_scale=cfg["t_scale"],
             fluid=fluid[gsl], T=np.asarray(tt)[gsl].astype(np.float16),
             **{f"u{d}": np.asarray(uu[d])[gsl].astype(np.float16) for d in range(3)})
    hist["final"] = final
    json.dump(hist, open(hist_path, "w"), **dump)
    if os.path.exists(ckpt):
        os.replace(ckpt, ckpt.replace("_ckpt.npz", "_ckpt_done.npz"))
    return {"n": n, "rows": rows, "shape": list(grid.shape), "cells": list(nc), "h_um": cfg["h_um"], "dt": cfg["dt"],
            "injected": heat_in, "design": des, "theirs": THEIRS, "done": True, "final": final,
            "records": hist["records"], "jobs": hist["jobs"]}


# The knobs of chip_micropillars_3d.run (fluidcraft.harness.knobs), with the environment variables the case always read. The Reynolds
# number is proportional to the flow rate (1128 at 3.6 LPM).
KNOBS = {"run": [
    Knob("grids", "ints", default=(1,), env="FLUIDCRAFT_MICROPILLARS_GRIDS", role="resolution", recorded_range=(1, 2),
         judged_min=1, doc="cells per 6.25 um, one run per value"),
    Knob("rows", "int", default=12, env="FLUIDCRAFT_MICROPILLARS_ROWS", recorded=(12, 24), doc="rows of pillars along the flow"),
    Knob("lpm", "float", default=3.6, env="FLUIDCRAFT_MICROPILLARS_LPM", recorded=(3.6,),
         regime=lambda lpm: {"Re": 1128.0 * lpm / 3.6}, doc="the die's flow rate in litres per minute"),
    Knob("budget", "float", default=6000.0, quick=300.0, env="FLUIDCRAFT_MICROPILLARS_BUDGET", role="run",
         doc="seconds of marching per grid; an unfinished run checkpoints and resumes"),
    Knob("dir", "str", default=".", env="FLUIDCRAFT_MICROPILLARS_DIR", role="io", doc="output and checkpoints"),
    Knob("frames", "bool", default=False, env="FLUIDCRAFT_MICROPILLARS_FRAMES", role="io",
         doc="planes of the last flow-through time, for a film"),
]}


def run_h11(quick: bool = False, spec: dict | None = None) -> dict:
    """``spec``: values of ``KNOBS["run"]`` (``None``: the environment variables or the defaults, as before)."""
    if spec is None:
        grids = [int(s) for s in os.environ.get("FLUIDCRAFT_MICROPILLARS_GRIDS", "1").replace("+", " ").split()]
        rows = int(os.environ.get("FLUIDCRAFT_MICROPILLARS_ROWS", "12"))
        lpm = float(os.environ.get("FLUIDCRAFT_MICROPILLARS_LPM", "3.6"))
        budget = float(os.environ.get("FLUIDCRAFT_MICROPILLARS_BUDGET", "300" if quick else "6000"))
        out_dir = os.environ.get("FLUIDCRAFT_MICROPILLARS_DIR", ".")
        filming = os.environ.get("FLUIDCRAFT_MICROPILLARS_FRAMES", "0") == "1"
        rate_tag = False                 # as before the knobs: checkpoints named by grid and rows only
    else:
        k = knobs.values(KNOBS["run"], spec, quick)
        grids, rows, lpm, budget, out_dir, filming = (list(k["grids"]), k["rows"], k["lpm"], k["budget"], k["dir"],
                                                      k["frames"])
        rate_tag = True
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for n in grids:
        try:
            # with a spec, a flow rate other than the die's gets its own checkpoint name, so that a run never resumes
            # another rate
            tag = f"h11_n{n}_r{rows}_lpm{lpm:g}" if rate_tag and lpm != 3.6 else None
            _, cells, ghost, _ = layout(n, rows)      # before the set-up allocates: refused when it cannot fit
            capacity.require_case("chip-micropillars-3d", [c + 2 * g for c, g in zip(cells, ghost)],
                                  f"chip-micropillars-3d at {n} cells per 6.25 um, {rows} rows")
            with capacity.cleared("chip-micropillars-3d"):   # cleared: no per-object checks inside
                r = run(n, rows, lpm, budget, out_dir, tag=tag, filming=filming)
        except capacity.DoesNotFit as ex:
            r = {"n": n, "refused": ex.result()}
        except Exception as ex:
            import traceback
            r = {"n": n, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()}
        runs.append(r)
        print("H11 done", {k: r.get(k) for k in ("n", "rows", "done", "resume", "error")}, flush=True)
    out = {"case": "H11", "host": socket.gethostname(), "runs": runs, "resume": any(r.get("resume") for r in runs),
           "passed": all(r.get("done") or r.get("resume") for r in runs)}
    from fluidcraft.cases.heat.coldplate_hotspot_3d import _refusal
    return _refusal(out, [(r["n"], r["refused"]) for r in runs if "refused" in r])


CASES = {"run": run_h11}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="fluidcraft.cases.heat.chip_micropillars_3d")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
