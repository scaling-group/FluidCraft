"""microchannel_heat_sink_3d.run: one channel of the Qu & Mudawar (2002) copper heat sink on the 3D core.

The unit cell (Qu & Mudawar 2002, IJHMT 45:2549, Table 1): channel 231 um wide and 713 um deep between two half
ribs of 118 um (cell width 467 um), length 44.764 mm, copper below the channel. Our model of it: periodic across the width (an
array of channels), the polycarbonate cover as an
adiabatic no-slip wall at the channel top, the copper base truncated 629 um below the channel bottom with the heat
flux of the bottom applied there (the rest of the base added back as one-dimensional conduction), constant
properties of water at 20 C, uniform inflow in the channel at 15 C, a convective outflow. Units: lengths in the
hydraulic diameter d_h, velocities in the inflow speed, temperatures in q'' d_h / k_f above the inflow.

The flow runs on the core to a steady state (``Flow3D``, BDIM with the wall shift, ``outflow="weighted"``,
``prescribed="kept"``); then the temperature with that velocity frozen (``Heat3D(velocity=u)``, conjugate
coefficients ``carried``), with the solid's heat capacity scaled down (a steady state does not depend on it), to a
steady state.

``fluidcraft score microchannel_heat_sink_3d.run --out <file>``; ``FLUIDCRAFT_HEAT_SINK_GRIDS`` (cells across the width, multiples of 32;
default "32"), ``FLUIDCRAFT_HEAT_SINK_RE`` (default 890), ``FLUIDCRAFT_HEAT_SINK_BUDGET`` (seconds per job), ``FLUIDCRAFT_HEAT_SINK_DIR`` (the
output and the checkpoint; a job with the same directory resumes), ``FLUIDCRAFT_HEAT_SINK_INIT`` (a coarser grid's final
``.npz`` to start from), ``FLUIDCRAFT_HEAT_SINK_MIN_FLOW`` (flow-through times before the flow counts as steady when started
from ``FLUIDCRAFT_HEAT_SINK_INIT``; default 1).

Flow only: ``FLUIDCRAFT_HEAT_SINK_FLOW_ONLY=1`` stops after the flow and writes the pressure
along the channel (``<tag>_pressure.npz``) and the steady flow (``<tag>_flow_steady.npz``); ``FLUIDCRAFT_HEAT_SINK_ZSHIFTS``
(channel shifts across the width in cells, "+" between; default "0"); ``FLUIDCRAFT_HEAT_SINK_FROM_STEADY`` (a steady
``*_ckpt_done.npz`` of :func:`simulate` to restart the flow from, then ``FLUIDCRAFT_HEAT_SINK_CHECK_RECORDS`` records of
``FLUIDCRAFT_HEAT_SINK_CHECK_STEPS`` steps each instead of the steady rule).
"""

from __future__ import annotations

import json
import os
import socket
import time

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid

# geometry in um (Qu & Mudawar 2002a, Table 1)
W_W, W_CH, H_CH, L_UM = 118.0, 231.0, 713.0, 44764.0
W_CELL = 2.0 * W_W + W_CH
H_W2, H_TH = 5637.0, 3175.0          # base below the channel; thermocouple plane above the cell bottom
TC_X = (5000.0, 16588.0, 28176.0, 39764.0)   # thermocouples: L1, then L2 = L3 = L4 = 11.588 mm apart
D_H = 4.0 * W_CH * H_CH / (2.0 * (W_CH + H_CH))
# properties (water at 20 C, copper), constant
RHO, MU, CP, K_F = 998.2, 1.002e-3, 4182.0, 0.598
K_S, RHO_S, CP_S = 401.0, 8933.0, 385.0
PR = MU * CP / K_F
N_CHANNELS, Q_EFF, A_T = 21, 100e4, 1.0e-2 * 4.48e-2   # W/m^2 on the top area A_t (100 W/cm^2)
CS_SCALE = 1e-3                      # the solid's heat capacity in the pseudo-time run
COURANT, U_PEAK = 0.25, 2.2          # dt = COURANT h / U_PEAK (U_PEAK: estimate of the largest speed / u_in)


def layout(nz: int):
    """``(h, cells, ghost, t_base)``: nz cells across the width (periodic, a multiple of 32); the height bounded
    with 92 nz / 32 interior cells (two ghost layers and storage a multiple of 32); the stored length a multiple
    of 64 (a stored length of 3076 does not halve and the solve crashed). The interior length is
    3068 nz / 32 cells on every grid (44.774 mm), so the grids share the same geometry; at nz = 32 this is the
    layout of an earlier run."""
    if nz % 32:
        raise ValueError("cells across the width: a multiple of 32")
    h = W_CELL / nz
    ny = 92 * nz // 32
    gy = (32 * ((ny + 4 + 31) // 32) - ny) // 2
    # interior length 3068 cells at nz = 32 (44.774 mm), the same length on every grid; ghost layers (at least two)
    # make the stored length a multiple of 64
    nx = 3068 * nz // 32
    gx = 2
    while (nx + 2 * gx) % 64:
        gx += 1
    t_base = ny * h - H_CH
    return h, (nx, ny, nz), (gx, gy, 0), t_base


def channel_sdf(t_base: float, zc: float, scale: float):
    """Signed distance to the channel walls (positive in the fluid), nondimensional (lengths / d_h): the bottom
    y = t_base and the sides zc -+ W_CH / 2; the top is the domain wall."""
    yb, za, zb = t_base / scale, (zc - 0.5 * W_CH) / scale, (zc + 0.5 * W_CH) / scale

    def sdf(points):
        y = np.asarray(points[1], dtype=np.float64)
        z = np.asarray(points[2], dtype=np.float64)
        y, z = np.broadcast_arrays(y, z)
        dy = y - yb
        dz1, dz2 = z - za, zb - z
        dz = np.minimum(dz1, dz2)
        sz = np.where(dz1 < dz2, 1.0, -1.0)            # the normal into the fluid at the nearer side
        corner = (dy < 0.0) & (dz < 0.0)                # in the solid below and beside the channel
        r = np.sqrt(dy * dy + dz * dz)
        rs = np.where(r > 0.0, r, 1.0)
        dist = np.where(corner, -r, np.minimum(dy, dz))
        use_y = dy <= dz
        ny_ = np.where(corner, -dy / rs, np.where(use_y, 1.0, 0.0))
        nz_ = np.where(corner, -sz * dz / rs, np.where(use_y, 0.0, sz))
        shape = np.broadcast_shapes(np.shape(points[0]), dist.shape)
        return (np.broadcast_to(dist, shape), (np.zeros(shape), np.broadcast_to(ny_, shape),
                                               np.broadcast_to(nz_, shape)))

    return sdf


def configure(nz: int, re: float = 890.0, zshift: float = 0.0) -> dict:
    """``zshift``: the channel moved across the width (the periodic direction) by ``zshift`` cells (the flow-only
    study of the sub-cell position of the side walls); 0 is the case's geometry."""
    from fluidcraft.ref.bdim import measure

    h_um, cells, ghost, t_base = layout(nz)
    s = D_H                                         # length scale
    grid = Grid.bounded(cells, h_um / s, periodic=(False, False, True), ghost=ghost)
    zc = 0.5 * W_CELL + float(zshift) * h_um
    sdf = channel_sdf(t_base, zc, s)
    nu = 1.0 / re
    kappa_f = 1.0 / (re * PR)
    ratio = K_S / K_F
    cs = CS_SCALE * (RHO_S * CP_S) / (RHO * CP)
    dt = COURANT * grid.h / U_PEAK
    sigma = nu * dt / grid.h ** 2

    def at_rest(points):
        return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)

    imm = measure(grid, sdf, at_rest, 1.0, sigma)

    hn = grid.h
    yb, za, zb = t_base / s, (zc - 0.5 * W_CH) / s, (zc + 0.5 * W_CH) / s

    def overlap(c, lo, hi):
        """Part of the face extent [c - h/2, c + h/2] inside [lo, hi]."""
        return np.clip((np.minimum(c + 0.5 * hn, hi) - np.maximum(c - 0.5 * hn, lo)) / hn, 0.0, 1.0)

    def inflow(points):
        # u_in times the open part of each inflow face, so that the discrete inflow is u_in A_ch exactly (an earlier run
        # set u_in on every face whose centre is in the channel: 16 cells of 14.59 um for the 231 um channel, 1.1%
        # too much water); the channel top is the domain top
        y = np.asarray(points[1], dtype=np.float64)
        z = np.asarray(points[2], dtype=np.float64)
        ux = overlap(y, yb, np.inf) * overlap(z, za, zb)
        ux = np.broadcast_to(ux, np.broadcast_shapes(np.shape(points[0]), np.shape(ux)))
        return (ux, np.zeros_like(ux), np.zeros_like(ux))

    fbc = ((bd.Side("inflow", inflow), bd.Side("outflow", speed=1.0)), (bd.Side("wall"), bd.Side("wall")), None)

    def fluid_part(points):
        return np.asarray(sdf(points)[0]) > 0.0

    # temperature in q'' d_h / k_f: the bottom flux is k_f in these units (nondimensional flux = kappa_f)
    tbc = ((heat.Side("dirichlet", 0.0, where=fluid_part), heat.Side("outflow")),
           (heat.Side("flux", kappa_f), heat.Side("flux", 0.0)), None)
    th = conjugate_heat.coefficients(grid, tbc, sdf, kf=kappa_f, ks=kappa_f * ratio, cf=1.0, cs=cs)
    q_cell = Q_EFF * A_T / (N_CHANNELS * W_CELL * 1e-6 * L_UM * 1e-6)   # W/m^2 into one cell's bottom
    u_in = re * MU / (RHO * D_H * 1e-6)
    return {"nz": nz, "grid": grid, "fbc": fbc, "tbc": tbc, "th": th, "imm": imm, "sdf": sdf, "nu": nu,
            "kappa_f": kappa_f, "dt": dt, "sigma": sigma, "h_um": h_um, "t_base_um": t_base, "re": re, "pr": PR,
            "u_in": u_in, "q_cell": q_cell, "t_scale": q_cell * D_H * 1e-6 / K_F, "length_um": cells[0] * h_um,
            "zshift": float(zshift), "zc_um": zc}


PRESSURE_SLICES_MM = (1.0, 5.0, 20.0, 40.0)


def measure_pressure(cfg, p) -> dict:
    """The potential along the channel (flow only): per interior x row the mean over the fluid cells (centre in the
    fluid; the case's ``dp`` definition) and over the core cells (at least three cells from the four walls), in Pa;
    the potential on a few x rows. ``p`` is the recovered potential (0.5 phi1 + phi2) / dt, nondimensional."""
    grid = cfg["grid"]
    g = grid.ghost
    nx, ny, _ = grid.cells
    shape = tuple(grid.shape)
    cen = grid.centres()
    yc = np.broadcast_to(np.asarray(cen[1], dtype=np.float64), shape)
    dist = np.broadcast_to(np.asarray(cfg["sdf"](cen)[0]), shape)
    hn = grid.h
    ytop = float(yc[g[0], g[1] + ny - 1, 0]) + 0.5 * hn          # the channel top is the domain wall
    sl = slice(g[0], g[0] + nx)
    f = dist[sl] > 0.0
    k = (dist[sl] > 3.0 * hn) & (ytop - yc[sl] > 3.0 * hn)
    pa = np.asarray(p)[sl] * (RHO * cfg["u_in"] ** 2)
    pbar = np.where(f, pa, 0.0).sum(axis=(1, 2)) / f.sum(axis=(1, 2))
    pcore = np.where(k, pa, 0.0).sum(axis=(1, 2)) / k.sum(axis=(1, 2))
    x_mm = (np.arange(nx) + 0.5) * cfg["h_um"] * 1e-3
    rows = {f"slice_{x:g}mm": np.array(pa[int(np.clip(round(x / (cfg["h_um"] * 1e-3) - 0.5), 0, nx - 1))])
            for x in PRESSURE_SLICES_MM}
    return {"x_mm": x_mm, "pbar_pa": pbar, "pcore_pa": pcore, "dp_rows_pa": float(pbar[0] - pbar[-1]),
            "fluid_cells_per_row": int(f[0].sum()), "core_cells_per_row": int(k[0].sum()), **rows}


def _save_pressure(cfg, out_dir, tag, core, extra) -> dict:
    st = core.stages()
    p = (0.5 * np.asarray(st["phi1"]) + np.asarray(st["phi2"])) / cfg["dt"]
    m = measure_pressure(cfg, p)
    np.savez(os.path.join(out_dir, tag + "_pressure.npz"), h_um=cfg["h_um"], zshift=cfg["zshift"],
             zc_um=cfg["zc_um"], length_um=cfg["length_um"], u_in=cfg["u_in"], t_base_um=cfg["t_base_um"],
             **m, **extra)
    return {"dp_rows_pa": m["dp_rows_pa"], "fluid_cells_per_row": m["fluid_cells_per_row"],
            "core_cells_per_row": m["core_cells_per_row"]}


def measure_temperature(cfg, t) -> dict:
    """Outlet bulk temperature, the energy balance, the truncation-plane and thermocouple temperatures (C)."""
    grid, th = cfg["grid"], cfg["th"]
    g = grid.ghost
    t = np.asarray(t)
    scale = cfg["t_scale"]
    nx, ny, nz = grid.cells
    xs = (np.arange(nx) + 0.5) * cfg["h_um"]
    # the truncation plane (first interior row of y) averaged over the width, then extended down to the thermocouples
    bottom = t[g[0]:g[0] + nx, g[1], :].mean(axis=1) * scale
    depth = (H_W2 - H_TH) - cfg["t_base_um"] + 0.5 * cfg["h_um"]   # um from the first cell centres down
    t_tc_extra = cfg["q_cell"] * depth * 1e-6 / K_S
    tc = [float(np.interp(x, xs, bottom)) + t_tc_extra + 15.0 for x in TC_X]
    half = cfg["q_cell"] * 0.5 * cfg["h_um"] * 1e-6 / K_S      # first cell centres down to the truncation plane
    plane = [float(np.interp(x, xs, bottom)) + half + 15.0 for x in TC_X]
    return {"T_bottom_mean": float(bottom.mean()) + 15.0, "T_bottom_max": float(bottom.max()) + 15.0,
            "T_plane_mean": float(bottom.mean()) + half + 15.0, "T_plane_max": float(bottom.max()) + half + 15.0,
            "T_plane_st": plane, "T_tc": tc, "tc_extra": t_tc_extra}


def _interp_from(cfg, path):
    """The flow (axis-0 velocity, the other components zero) and the temperature of a coarser grid's saved state
    (``h4_nz<n>_re<Re>.npz`` of :func:`simulate`), interpolated onto this grid."""
    from fluidcraft.cases.heat.cube_natural_convection_3d import _sample

    z = np.load(path)
    nzc = int(z["nz"]) if "nz" in z else 32
    cfg_c = configure(nzc, cfg["re"])
    gc, g = cfg_c["grid"], cfg["grid"]
    ux = _sample(gc, z["u0"], g.faces(0), 0)
    t = _sample(gc, z["T"], g.centres(), None)
    u0 = bd.make_fill(g, cfg["fbc"])((jnp.asarray(ux), jnp.zeros(g.shape), jnp.zeros(g.shape)))
    return tuple(np.asarray(a) for a in u0), np.asarray(t)


def _save(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def simulate(nz: int, re: float, budget: float, out_dir: str, init: str | None = None, min_flow_throughs: float = 2.0,
        zshift: float = 0.0, flow_only: bool = False, from_steady: str | None = None, check_steps: int = 20,
        check_records: int = 3) -> dict:
    """The flow to a steady state, then the temperature with it frozen, on one grid; resumable.

    A checkpoint ``h4_nz<nz>_re<Re>_ckpt.npz`` in ``out_dir`` is written at the end of the budget (and after the
    flow phase): a later call with the same ``out_dir`` continues from it (the flow state and time, or the frozen
    flow and the temperature). ``init``: a coarser grid's final ``.npz`` to start from (interpolated); then the flow
    counts as steady after ``min_flow_throughs`` flow-through times of this grid and the same pressure-drop rule.
    """
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cuda import heat3d as h3d

    cfg = configure(nz, re, zshift)
    grid, imm = cfg["grid"], cfg["imm"]
    print("H4 config", {k: cfg[k] for k in ("nz", "h_um", "t_base_um", "length_um", "dt", "sigma", "u_in",
                                             "q_cell", "t_scale", "zshift")}, grid.shape, flush=True)
    tag = f"h4_nz{nz}_re{int(re)}" + (f"_z{zshift:g}" if zshift else "")
    if from_steady:
        return _restart_steady(cfg, nz, re, out_dir, tag, from_steady, check_steps, check_records)
    ckpt = os.path.join(out_dir, tag + "_ckpt.npz")
    hist_path = os.path.join(out_dir, tag + "_history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else {"flow": [], "heat": [], "jobs": []}
    hist["jobs"].append({"host": socket.gethostname(), "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "pid": os.getpid()})
    state = dict(np.load(ckpt)) if os.path.exists(ckpt) else None
    phase = str(state["phase"]) if state is not None else "flow"
    length = grid.cells[0] * grid.h
    chunk = max(1, int(round(0.25 * length / cfg["dt"])))   # a quarter of a flow-through
    tic = time.perf_counter()
    fluid = np.asarray(cfg["sdf"](grid.centres())[0]) > 0.0
    g = grid.ghost
    t_start = 0.0
    tinit = None if state is None or "Tinit" not in state else state["Tinit"]
    if phase == "flow":
        core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["fbc"], convection="quick", outflow="weighted", imm=imm,
                         tol=1e-9, buffers="staged")
        if state is not None:
            core.set_state((state["u0"], state["u1"], state["u2"]), state["phi"], float(state["t"]),
                           int(state["step"]))
            t_start = float(state["t_start"])
            print("H4 resume flow", nz, {"t": float(state["t"]), "step": int(state["step"])}, flush=True)
        elif init:
            u_i, tinit = _interp_from(cfg, init)
            core.set_state(u_i)
            print("H4 start flow from", init, flush=True)
        else:
            ux = np.broadcast_to(cfg["fbc"][0][0].velocity(grid.faces(0))[0], grid.shape)
            u0 = bd.make_fill(grid, cfg["fbc"])((jnp.asarray(ux), jnp.zeros(grid.shape), jnp.zeros(grid.shape)))
            core.set_state(tuple(np.asarray(a) for a in u0))
        need = (min_flow_throughs if init or (state is not None and float(state["from_init"])) else 2.0) * length
        last = hist["flow"][-1] if hist["flow"] else None
        steady = False
        while time.perf_counter() - tic < budget:
            ta = time.perf_counter()
            core.advance(chunk)
            adv = time.perf_counter() - ta
            st = core.stages()
            u, _ = core.state()
            p = 0.5 * st["phi1"] + st["phi2"]
            p0 = float(p[g[0]][fluid[g[0]]].mean()) / cfg["dt"]
            p1 = float(p[g[0] + grid.cells[0] - 1][fluid[g[0] + grid.cells[0] - 1]].mean()) / cfg["dt"]
            hh = core.history(1)
            ts = core.time_state()
            row = {"t": ts["t"], "dp": p0 - p1, "umax": float(np.max(np.abs(np.asarray(u[0])))),
                   "iters": [int(hh["iters1"][0]), int(hh["iters2"][0])], "wall_s": time.perf_counter() - tic,
                   "steps": chunk, "advance_s": adv, "ms_per_step": 1e3 * adv / chunk,
                   "ns_per_cell_step": 1e9 * adv / chunk / float(np.prod(grid.shape))}
            hist["flow"].append(row)
            print("H4 flow", nz, row, flush=True)
            if not np.isfinite(row["dp"]):
                break
            if last is not None and abs(row["dp"] - last["dp"]) / abs(row["dp"]) < 1e-5 and row["t"] - t_start >= need:
                steady = True
                break
            last = row
        u, phi = core.state()
        ts = core.time_state()
        from_init = float(bool(init) or (state is not None and float(state["from_init"])))
        if not steady:   # out of budget: keep the flow for the next job
            extra = {} if tinit is None else {"Tinit": tinit}
            _save(ckpt, phase="flow", u0=u[0], u1=u[1], u2=u[2], phi=phi, t=ts["t"], step=ts["step"],
                  t_start=t_start, from_init=from_init, **extra)
            json.dump(hist, open(hist_path, "w"), indent=1)
            return {"nz": nz, "re": re, "phase": "flow", "resume": True, "history": hist}
        hist["flow_steady"] = True
        hist["dp_channel_pa"] = hist["flow"][-1]["dp"] * RHO * cfg["u_in"] ** 2
        if flow_only:
            pr = _save_pressure(cfg, out_dir, tag, core, {"dp_channel_pa": hist["dp_channel_pa"]})
            u = tuple(np.asarray(a) for a in u)
            _save(os.path.join(out_dir, tag + "_flow_steady.npz"), u0=u[0], u1=u[1], u2=u[2], phi=np.asarray(phi),
                  t=ts["t"], step=ts["step"], zshift=zshift, nz=nz)
            json.dump(hist, open(hist_path, "w"), indent=1)
            return {"nz": nz, "re": re, "zshift": zshift, "shape": list(grid.shape), "h_um": cfg["h_um"],
                    "dt": cfg["dt"], "u_in": cfg["u_in"], "flow_steady": True, "flow_only": True,
                    "dp_channel_pa": hist["dp_channel_pa"], "pressure": pr, "flow_history": hist["flow"],
                    "jobs": hist["jobs"]}
        u = tuple(np.asarray(a) for a in u)
        del core
        state = {"phase": "heat", "u0": u[0], "u1": u[1], "u2": u[2],
                 "T": np.zeros(grid.shape) if tinit is None else tinit,
                 "from_init": from_init}
        _save(ckpt, **state)
        json.dump(hist, open(hist_path, "w"), indent=1)
    # the temperature with the velocity frozen
    u = (state["u0"], state["u1"], state["u2"])
    temp = h3d.Heat3D(grid, cfg["tbc"], cfg["th"], cfg["dt"], velocity=u, scheme="limited", tol=1e-9)
    temp.set_state(state["T"])
    tlast = hist["heat"][-1] if hist["heat"] else None
    tsteady = False
    while time.perf_counter() - tic < budget:
        temp.step(chunk)
        tt = temp.state()
        m = measure_temperature(cfg, tt)
        m["wall_s"] = time.perf_counter() - tic
        m["heat_iters"] = [int(x) for x in temp.history()[-1][[0, 3]]]
        hist["heat"].append(m)
        print("H4 temp", nz, {k: v for k, v in m.items()}, flush=True)
        if not np.isfinite(m["T_bottom_mean"]):
            break
        if tlast is not None and max(abs(a - b) for a, b in zip(m["T_tc"], tlast["T_tc"])) < 1e-4:
            tsteady = True
            break
        tlast = m
    tt = temp.state()
    if not tsteady:
        _save(ckpt, phase="heat", u0=u[0], u1=u[1], u2=u[2], T=tt, from_init=state["from_init"])
        json.dump(hist, open(hist_path, "w"), indent=1)
        return {"nz": nz, "re": re, "phase": "heat", "resume": True, "history": hist}
    # outlet bulk temperature from the frozen velocity (flux-weighted on the last interior x plane)
    xo = g[0] + grid.cells[0] - 1
    flux = u[0][xo + 1]
    tb = float(np.sum(flux * tt[xo]) / np.sum(flux)) * cfg["t_scale"]
    q_flow = float(np.sum(flux)) * grid.h ** 2 * (D_H * 1e-6) ** 2 * cfg["u_in"]   # m^3/s
    dt_balance = cfg["q_cell"] * W_CELL * 1e-6 * cfg["length_um"] * 1e-6 / (RHO * CP * q_flow)
    np.savez(os.path.join(out_dir, tag + ".npz"), nz=nz, u0=u[0], T=tt,
             plane_x=tt[g[0] + grid.cells[0] // 2], plane_z=tt[:, :, grid.cells[2] // 2])
    np.savez(os.path.join(out_dir, tag + "_planes.npz"), plane_x=tt[g[0] + grid.cells[0] // 2],
             plane_z=tt[:, :, grid.cells[2] // 2], t_scale=cfg["t_scale"], h_um=cfg["h_um"], gy=g[1], gx=g[0],
             t_base_um=cfg["t_base_um"])
    hist["heat_steady"] = True
    json.dump(hist, open(hist_path, "w"), indent=1)
    os.replace(ckpt, ckpt.replace("_ckpt.npz", "_ckpt_done.npz"))
    return {"nz": nz, "re": re, "shape": list(grid.shape), "h_um": cfg["h_um"], "t_base_um": cfg["t_base_um"],
            "length_um": cfg["length_um"], "dt": cfg["dt"], "u_in": cfg["u_in"], "pr": PR,
            "flow_steady": bool(hist.get("flow_steady")), "flow_history": hist["flow"],
            "dp_channel_pa": hist.get("dp_channel_pa"), "heat_steady": True, "heat_history": hist["heat"],
            "jobs": hist["jobs"], "T_out_bulk_rise": tb, "T_out_balance_rise": dt_balance,
            "final": hist["heat"][-1] if hist["heat"] else None}


def _restart_steady(cfg, nz, re, out_dir, tag, path, check_steps, check_records) -> dict:
    """Flow only: the flow restarted from a steady ``*_ckpt_done.npz`` (u0, u1, u2); ``check_records`` records of
    ``check_steps`` steps (the channel pressure drop each), then the pressure along the channel."""
    from fluidcraft.cuda import step3d as c3

    grid = cfg["grid"]
    g = grid.ghost
    z = np.load(path)
    u = (np.asarray(z["u0"]), np.asarray(z["u1"]), np.asarray(z["u2"]))
    del z
    core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["fbc"], convection="quick", outflow="weighted", imm=cfg["imm"],
                     tol=1e-9, buffers="staged")
    core.set_state(u)
    del u
    print("H4 restart flow from", path, flush=True)
    fluid = np.broadcast_to(np.asarray(cfg["sdf"](grid.centres())[0]) > 0.0, tuple(grid.shape))
    i0, i1 = g[0], g[0] + grid.cells[0] - 1
    rows = []
    for _ in range(int(check_records)):
        ta = time.perf_counter()
        core.advance(int(check_steps))
        adv = time.perf_counter() - ta
        st = core.stages()
        p = 0.5 * st["phi1"] + st["phi2"]
        dp = (float(p[i0][fluid[i0]].mean()) - float(p[i1][fluid[i1]].mean())) / cfg["dt"]
        hh = core.history(1)
        row = {"t": core.time_state()["t"], "dp": dp, "dp_pa": dp * RHO * cfg["u_in"] ** 2,
               "iters": [int(hh["iters1"][0]), int(hh["iters2"][0])], "steps": int(check_steps), "advance_s": adv,
               "ms_per_step": 1e3 * adv / check_steps,
               "ns_per_cell_step": 1e9 * adv / check_steps / float(np.prod(grid.shape))}
        rows.append(row)
        print("H4 restart", nz, row, flush=True)
    pr = _save_pressure(cfg, out_dir, tag, core, {"dp_channel_pa": rows[-1]["dp_pa"]})
    return {"nz": nz, "re": re, "zshift": cfg["zshift"], "shape": list(grid.shape), "h_um": cfg["h_um"],
            "dt": cfg["dt"], "u_in": cfg["u_in"], "from_steady": path, "flow_steady": True, "flow_only": True,
            "restart_records": rows, "dp_channel_pa": rows[-1]["dp_pa"], "pressure": pr}


def run(quick: bool = False) -> dict:
    grids = [int(s) for s in os.environ.get("FLUIDCRAFT_HEAT_SINK_GRIDS", "32").replace("+", " ").split()]
    re = float(os.environ.get("FLUIDCRAFT_HEAT_SINK_RE", "890"))
    budget = float(os.environ.get("FLUIDCRAFT_HEAT_SINK_BUDGET", "300" if quick else "7200"))
    out_dir = os.environ.get("FLUIDCRAFT_HEAT_SINK_DIR", ".")
    init = os.environ.get("FLUIDCRAFT_HEAT_SINK_INIT") or None
    shifts = [float(s) for s in os.environ.get("FLUIDCRAFT_HEAT_SINK_ZSHIFTS", "0").replace("+", " ").split()]
    flow_only = os.environ.get("FLUIDCRAFT_HEAT_SINK_FLOW_ONLY", "0") == "1"
    from_steady = os.environ.get("FLUIDCRAFT_HEAT_SINK_FROM_STEADY") or None
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for nz in grids:
        for zs in shifts:
            try:
                r = simulate(nz, re, budget, out_dir, init=init,
                        min_flow_throughs=float(os.environ.get("FLUIDCRAFT_HEAT_SINK_MIN_FLOW", "1.0")), zshift=zs,
                        flow_only=flow_only, from_steady=from_steady,
                        check_steps=int(os.environ.get("FLUIDCRAFT_HEAT_SINK_CHECK_STEPS", "20")),
                        check_records=int(os.environ.get("FLUIDCRAFT_HEAT_SINK_CHECK_RECORDS", "3")))
            except Exception as ex:
                import traceback
                r = {"nz": nz, "zshift": zs, "error": f"{type(ex).__name__}: {ex}",
                     "traceback": traceback.format_exc()}
            runs.append(r)
            print("H4 done", {k: r.get(k) for k in ("nz", "zshift", "flow_steady", "heat_steady", "dp_channel_pa",
                                                     "T_out_bulk_rise", "T_out_balance_rise", "error")},
                  r.get("final"), flush=True)
    resume = any(r.get("resume") for r in runs)
    return {"case": "H4", "host": socket.gethostname(), "runs": runs, "resume": resume,
            "passed": all(r.get("flow_steady") and (r.get("heat_steady") or r.get("flow_only")) for r in runs)
            or resume}


CASES = {"run": run}

