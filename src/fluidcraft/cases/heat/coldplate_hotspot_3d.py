"""coldplate_hotspot_3d.run: a cold-plate section with a hot spot on the 3D core.

The heat-transfer showcase: four parallel microchannels in a copper plate, conjugate, laminar, with a heat flux
at the base that is not uniform (a background flux plus a hot spot). The field-valued flux is the existing
mechanism of the temperature boundaries (``heat.Side("flux", value)`` with ``value(points)`` on the plane, turned
into a heat source in the first cells by ``heat.coefficients`` and ``conjugate_heat.coefficients``); a volumetric source
field is ``conjugate_heat.coefficients(source=...)``. Both reach the device as the source array of ``Heat3D``.

Parts:

* :func:`manufactured`: steady conduction with a field-valued bottom flux, a volumetric source field and a
  top wall at a given temperature, against the exact solution, on three grids (reference layer, and the device
  with ``device=True``); run by the tests.
* ``coldplate_hotspot_3d.run`` (:func:`run_h5`, one grid by :func:`run`): the case. Flow to a steady state on the core (BDIM with the wall shift, ``outflow=
  "weighted"``), then the temperature with that velocity frozen (``Heat3D(velocity=u)``, conjugate ``carried``,
  the solid's heat capacity scaled down; the steady state does not depend on it).
  ``fluidcraft score coldplate_hotspot_3d.run --out <file>``; ``FLUIDCRAFT_COLDPLATE_GRIDS`` (cells across a channel, "+" between;
  default "8+16+32"), ``FLUIDCRAFT_COLDPLATE_RE`` (default 500), ``FLUIDCRAFT_COLDPLATE_BUDGET`` (seconds per grid),
  ``FLUIDCRAFT_COLDPLATE_DIR`` (output and checkpoints; a job with the same directory resumes), ``FLUIDCRAFT_COLDPLATE_INIT`` (a coarser
  grid's ``h5_nc<n>_fields.npz``: the temperature phase starts from its temperature).

Geometry (um): plate 10 000 long (x, the flow) and 4 000 wide (z); four channels 500 wide and 1 000 deep at a
pitch of 1 000 with half fins of 250 at the plate edges; a base 500 thick below the channels; the channel tops are
the domain top (an adiabatic no-slip cover, as H4). Every edge is a multiple of 250 um, so the walls and the edges
of the hot spot lie on cell faces on every grid (cells across a channel a multiple of 2): the grids form a clean
refinement sequence and the sub-cell wall position (theme A) is the same on all of them.
Water at 20 C and copper, constant properties (H4's); plug inflow at 15 C in every channel (an ideal manifold);
the solid's end faces and side faces adiabatic. Base flux 50 W/cm^2 everywhere and 300 W/cm^2 on the hot spot
x in [4 000, 6 000], z in [2 250, 3 750] (over channels 3 and 4). Units: lengths in the hydraulic diameter, speeds
in the inflow speed, temperatures in Q_REF d_h / k_f above the inflow.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time

import jax.numpy as jnp
import numpy as np

from fluidcraft import capacity
from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import boundary as bd
from fluidcraft.ref import conjugate_heat, heat, pressure_readout
from fluidcraft.ref.grid import Grid

# geometry in um
L_UM, W_UM = 10000.0, 4000.0
W_CH, H_CH, PITCH, N_CH = 500.0, 1000.0, 1000.0, 4
T_BASE = 500.0
H_UM = T_BASE + H_CH
CHANNELS = tuple((0.5 * (PITCH - W_CH) + i * PITCH, 0.5 * (PITCH - W_CH) + i * PITCH + W_CH) for i in range(N_CH))
HOT_X, HOT_Z = (4000.0, 6000.0), (2250.0, 3750.0)
Q_BG, Q_HOT = 50e4, 300e4            # W/m^2 (50 and 300 W/cm^2)
Q_REF = Q_BG
D_H = 2.0 * W_CH * H_CH / (W_CH + H_CH)
# properties (H4: water at 20 C, copper), constant
RHO, MU, CP, K_F = 998.2, 1.002e-3, 4182.0, 0.598
K_S, RHO_S, CP_S = 401.0, 8933.0, 385.0
PR = MU * CP / K_F
CS_SCALE = 1e-3
COURANT, U_PEAK = 0.25, 2.2
T_IN = 15.0


def hot_flux_si(x_um, z_um):
    """The base heat flux in W/m^2 at points of the base plane."""
    x, z = np.asarray(x_um, dtype=np.float64), np.asarray(z_um, dtype=np.float64)
    hot = (x > HOT_X[0]) & (x < HOT_X[1]) & (z > HOT_Z[0]) & (z < HOT_Z[1])
    return np.where(hot, Q_HOT, Q_BG)


def total_heat_w() -> float:
    a_hot = (HOT_X[1] - HOT_X[0]) * (HOT_Z[1] - HOT_Z[0]) * 1e-12
    return Q_BG * L_UM * W_UM * 1e-12 + (Q_HOT - Q_BG) * a_hot


def coarsens_evenly(stored: int) -> bool:
    """Whether a stored size on axis 2 stays even on every multigrid level but the last (``cuda/poisson3d``: "coarse
    axis 2 must be even"): it halves while even and at least 8 (``fluidcraft.ref.multigrid._coarsen_flags``), so the
    size where it stops must be even. 96 and 192 do (they stop at 6); 160 and 288 do not (5 and 9); an earlier run
    failed on them at 16 and 32 cells across a channel."""
    s = int(stored)
    while s % 2 == 0 and s >= 8:
        s //= 2
    return s % 2 == 0


def layout(nc: int):
    """``(h_um, cells, ghost)``: ``nc`` cells across a channel (even); axes 1 and 2 stored as multiples of 32 with at
    least two ghost layers, axis 2 also coarsening evenly (:func:`coarsens_evenly`), axis 0 a multiple of 64."""
    if nc % 2:
        raise ValueError("cells across a channel: even (the half fins are a quarter of a channel)")
    h = W_CH / nc
    cells = (int(round(L_UM / h)), int(round(H_UM / h)), int(round(W_UM / h)))
    ghost = []
    for axis, (n, m) in enumerate(zip(cells, (64, 32, 32))):
        g = 2
        while (n + 2 * g) % m or (axis == 2 and not coarsens_evenly(n + 2 * g)):
            g += 1
        ghost.append(g)
    return h, cells, tuple(ghost)


def channel_sdf(scale: float):
    """Signed distance to the four channels (positive in the fluid), nondimensional (lengths / ``scale``): channel
    ``i`` is ``y > T_BASE``, ``za_i < z < zb_i``; its top is the domain wall. The normal points into the fluid."""
    yb = T_BASE / scale
    chans = [(a / scale, b / scale) for a, b in CHANNELS]

    def sdf(points):
        y = np.asarray(points[1], dtype=np.float64)
        z = np.asarray(points[2], dtype=np.float64)
        y, z = np.broadcast_arrays(y, z)
        best = np.full(y.shape, -np.inf)
        ny_ = np.zeros(y.shape)
        nz_ = np.zeros(y.shape)
        for za, zb in chans:
            dy, d1, d2 = y - yb, z - za, zb - z
            inside = (dy > 0.0) & (d1 > 0.0) & (d2 > 0.0)
            din = np.minimum(dy, np.minimum(d1, d2))
            oz = np.maximum(np.maximum(za - z, z - zb), 0.0)
            oy = np.maximum(yb - y, 0.0)
            r = np.sqrt(oz * oz + oy * oy)
            d = np.where(inside, din, -r)
            rs = np.where(r > 0.0, r, 1.0)
            # inside: the nearest wall; outside: from the point towards the channel
            in_ny = np.where(dy <= np.minimum(d1, d2), 1.0, 0.0)
            in_nz = np.where(in_ny > 0.0, 0.0, np.where(d1 <= d2, 1.0, -1.0))
            out_ny = np.where(r > 0.0, oy / rs, 1.0)
            out_nz = np.where(r > 0.0, np.where(z < za, oz, -oz) / rs, 0.0)
            take = d > best
            best = np.where(take, d, best)
            ny_ = np.where(take, np.where(inside, in_ny, out_ny), ny_)
            nz_ = np.where(take, np.where(inside, in_nz, out_nz), nz_)
        shape = np.broadcast_shapes(np.shape(points[0]), best.shape)
        return (np.broadcast_to(best, shape), (np.zeros(shape), np.broadcast_to(ny_, shape),
                                               np.broadcast_to(nz_, shape)))

    return sdf


def configure(nc: int, re: float = 500.0) -> dict:
    from fluidcraft.ref.bdim import measure

    h_um, cells, ghost = layout(nc)
    s = D_H
    grid = Grid.bounded(cells, h_um / s, periodic=(False, False, False), ghost=ghost)
    sdf = channel_sdf(s)
    nu = 1.0 / re
    kappa_f = 1.0 / (re * PR)
    ratio = K_S / K_F
    # the solid's heat capacity, scaled down (CS_SCALE): the steady state does not depend on it
    cs = CS_SCALE * (RHO_S * CP_S) / (RHO * CP)
    dt = COURANT * grid.h / U_PEAK
    sigma = nu * dt / grid.h ** 2

    def at_rest(points):
        return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)

    imm = measure(grid, sdf, at_rest, 1.0, sigma)
    hn = grid.h
    yb = T_BASE / s

    def overlap(c, lo, hi):
        return np.clip((np.minimum(c + 0.5 * hn, hi) - np.maximum(c - 0.5 * hn, lo)) / hn, 0.0, 1.0)

    def inflow(points):
        # u_in times the open part of each inflow face (H4): the discrete inflow is u_in A_ch per channel
        y = np.asarray(points[1], dtype=np.float64)
        z = np.asarray(points[2], dtype=np.float64)
        oz = sum(overlap(z, a / s, b / s) for a, b in CHANNELS)
        ux = overlap(y, yb, np.inf) * oz
        ux = np.broadcast_to(ux, np.broadcast_shapes(np.shape(points[0]), np.shape(ux)))
        return (ux, np.zeros_like(ux), np.zeros_like(ux))

    fbc = ((bd.Side("inflow", inflow), bd.Side("outflow", speed=1.0)), (bd.Side("wall"), bd.Side("wall")),
           (bd.Side("wall"), bd.Side("wall")))

    def fluid_part(points):
        return np.asarray(sdf(points)[0]) > 0.0

    def base_flux(points):
        # nondimensional: a flux Q_REF is k_f in temperature units Q_REF d_h / k_f
        return kappa_f * hot_flux_si(np.asarray(points[0]) * s, np.asarray(points[2]) * s) / Q_REF

    tbc = ((heat.Side("dirichlet", 0.0, where=fluid_part), heat.Side("outflow")),
           (heat.Side("flux", base_flux), heat.Side("flux", 0.0)),
           (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
    th = conjugate_heat.coefficients(grid, tbc, sdf, kf=kappa_f, ks=kappa_f * ratio, cf=1.0, cs=cs)
    u_in = re * MU / (RHO * D_H * 1e-6)
    return {"nc": nc, "grid": grid, "fbc": fbc, "tbc": tbc, "th": th, "imm": imm, "sdf": sdf, "nu": nu,
            "kappa_f": kappa_f, "dt": dt, "sigma": sigma, "h_um": h_um, "re": re, "pr": PR, "u_in": u_in,
            "t_scale": Q_REF * D_H * 1e-6 / K_F, "base_flux": base_flux}


def injected_heat(cfg) -> dict:
    """The heat the discrete source puts in (W) against the exact integral of the base flux."""
    grid = cfg["grid"]
    h_m = cfg["h_um"] * 1e-6
    # source in nondimensional units: q_nd / h_nd per first cell; times h_nd^3 gives q_nd h_nd^2
    src = float(np.sum(np.asarray(cfg["th"].source))) * grid.h ** 3
    watts = src / cfg["kappa_f"] * Q_REF * (D_H * 1e-6) ** 2
    exact = total_heat_w()
    return {"discrete_w": watts, "exact_w": exact, "rel": watts / exact - 1.0, "h_m": h_m}


# --------------------------------------------------------------------------- measures


def measure_temperature(cfg, t, u0=None) -> dict:
    """Base-plane temperatures (C): the peak and its place, the hot-spot mean, the mean; with ``u0`` (x-faces)
    the outlet bulk temperature of each channel and of all, and the energy balance."""
    grid = cfg["grid"]
    g = grid.ghost
    nx, ny, nz = grid.cells
    t = np.asarray(t)
    scale = cfg["t_scale"]
    s = D_H
    h_um = cfg["h_um"]
    xs = (np.arange(nx) + 0.5) * h_um
    zs = (np.arange(nz) + 0.5) * h_um
    first = t[g[0]:g[0] + nx, g[1], g[2]:g[2] + nz] * scale
    q = hot_flux_si(xs[:, None], zs[None, :])
    base = first + q * 0.5 * h_um * 1e-6 / K_S + T_IN      # first cell centres down to the base plane
    hot = (xs[:, None] > HOT_X[0]) & (xs[:, None] < HOT_X[1]) & (zs[None, :] > HOT_Z[0]) & (zs[None, :] < HOT_Z[1])
    i, k = np.unravel_index(int(np.argmax(base)), base.shape)
    out = {"T_base_max": float(base.max()), "x_max_mm": float(xs[i] * 1e-3), "z_max_mm": float(zs[k] * 1e-3),
           "T_hot_mean": float(base[hot].mean()), "T_base_mean": float(base.mean()),
           "T_base_min": float(base.min())}
    if u0 is not None:
        xo = g[0] + nx - 1
        inner = np.asarray(grid.cell_mask())[xo]                 # interior cells of the plane (no ghost rows)
        flux = np.where(inner, np.asarray(u0)[xo + 1], 0.0)
        tt = t[xo]
        zc = np.asarray(grid.centres()[2])[0]
        per = []
        for i in range(N_CH):
            # each channel with the fin halves beside it, so that the faces of the immersed band (partly open,
            # centres just outside the nominal walls) count with their channel; the channels' sum is the total
            m = (zc >= i * PITCH / s) & (zc < (i + 1) * PITCH / s)
            per.append(float(np.sum((flux * tt)[m]) / np.sum(flux[m])) * scale + T_IN)
        total = float(np.sum(flux * tt) / np.sum(flux)) * scale
        q_flow = float(np.sum(flux)) * grid.h ** 2 * (s * 1e-6) ** 2 * cfg["u_in"]
        out.update({"T_out_channels": per, "T_out_bulk_rise": total, "flow_m3s": q_flow,
                    "T_out_balance_rise": total_heat_w() / (RHO * CP * q_flow)})
    return out


STATIONS_MM = (0.5, 9.5)


def measure_pressure(cfg, p) -> dict:
    """Core-cell read-out (fluidcraft.ref.pressure_readout, 3 cells from every immersed wall and from the cover) of the pressure
    along the channels: per x row the mean over the core cells of all four channels (Pa); the drop first row to last
    row; the same with every fluid cell (the old H4 definition, for history)."""
    grid = cfg["grid"]
    g = grid.ghost
    nx = grid.cells[0]
    shape = tuple(grid.shape)
    cen = grid.centres()
    dist = np.broadcast_to(np.asarray(cfg["sdf"](cen)[0]), shape)
    yc = np.broadcast_to(np.asarray(cen[1]), shape)
    ytop = grid.lengths[1]
    sl = slice(g[0], g[0] + nx)
    inner = np.asarray(grid.cell_mask())[sl]
    core = pressure_readout.interior_mask(dist[sl], grid.h, pressure_readout.D_MIN_CELLS, extra=(ytop - yc[sl],)) & inner
    fluid = (dist[sl] > 0.0) & inner
    pa = np.asarray(p)[sl] * (RHO * cfg["u_in"] ** 2)
    pcore = np.where(core, pa, 0.0).sum(axis=(1, 2)) / core.sum(axis=(1, 2))
    pfluid = np.where(fluid, pa, 0.0).sum(axis=(1, 2)) / fluid.sum(axis=(1, 2))
    x_mm = (np.arange(nx) + 0.5) * cfg["h_um"] * 1e-3
    # the fully developed gradient over the last 40% of the length (least squares), core cells
    m = x_mm >= 0.6 * L_UM * 1e-3
    grad = -float(np.polyfit(x_mm[m] * 1e-3, pcore[m], 1)[0])
    # between two stations clear of the inlet corner and the outlet (linear between cell centres), as OpenFOAM's
    dp_st = float(np.interp(STATIONS_MM[0], x_mm, pcore) - np.interp(STATIONS_MM[1], x_mm, pcore))
    return {"x_mm": x_mm, "p_core_pa": pcore, "p_fluid_pa": pfluid, "dp_core_pa": float(pcore[0] - pcore[-1]),
            "dp_core_stations_pa": dp_st,
            "dp_fluid_pa": float(pfluid[0] - pfluid[-1]), "grad_core_pa_m": grad,
            "core_cells_per_row": int(core[0].sum()), "fluid_cells_per_row": int(fluid[0].sum())}


def _save(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- the run


def temperature_from(cfg, path) -> np.ndarray:
    """A coarser grid's saved temperature (``h5_nc<n>_fields.npz``) interpolated (multilinear) onto this grid's cells,
    nondimensional; the start of the temperature phase only (the steady state does not depend on it)."""
    from fluidcraft.cases.heat.cube_natural_convection_3d import _sample

    z = np.load(path)
    gc = Grid.bounded(tuple(int(v) for v in z["cells"]), float(z["h_um"]) / D_H, periodic=(False, False, False),
                      ghost=tuple(int(v) for v in z["ghost"]))
    tc = np.asarray(z["T"], dtype=np.float64) / cfg["t_scale"]
    del z
    # the ghost layers carry no temperature of the interior: extend the outer interior cells into them, so that the
    # fine cells between the boundary and the first coarse centre take the coarse boundary-cell value
    for e, (g, n) in enumerate(zip(gc.ghost, gc.cells)):
        idx = np.clip(np.arange(gc.shape[e]), g, g + n - 1)
        tc = np.take(tc, idx, axis=e)
    return _sample(gc, tc, cfg["grid"].centres(), None)


def run(nc: int, re: float, budget: float, out_dir: str, init: str | None = None) -> dict:
    """The flow to a steady state, then the temperature with it frozen, on one grid; resumable from the checkpoint
    ``h5_nc<nc>_ckpt.npz`` in ``out_dir``. ``init``: a coarser grid's ``h5_nc<n>_fields.npz`` whose temperature
    starts the temperature phase (only before its first step)."""
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cuda import heat3d as h3d

    cfg = configure(nc, re)
    grid = cfg["grid"]
    g = grid.ghost
    heat_in = injected_heat(cfg)
    print("H5 config", {k: cfg[k] for k in ("nc", "h_um", "dt", "sigma", "u_in", "t_scale")}, grid.shape, heat_in,
          flush=True)
    tag = f"h5_nc{nc}"
    ckpt = os.path.join(out_dir, tag + "_ckpt.npz")
    hist_path = os.path.join(out_dir, tag + "_history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else {"flow": [], "heat": [], "jobs": []}
    hist["jobs"].append({"host": socket.gethostname(), "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "pid": os.getpid()})
    state = dict(np.load(ckpt)) if os.path.exists(ckpt) else None
    phase = str(state["phase"]) if state is not None else "flow"
    length = grid.cells[0] * grid.h
    chunk = max(1, int(round(0.25 * length / cfg["dt"])))     # a quarter of a flow-through
    tic = time.perf_counter()
    fluid = (np.asarray(cfg["sdf"](grid.centres())[0]) > 0.0) & np.asarray(grid.cell_mask())
    i0, i1 = g[0], g[0] + grid.cells[0] - 1
    if phase == "flow":
        core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["fbc"], convection="quick", outflow="weighted",
                         imm=cfg["imm"], tol=1e-9, buffers="staged")
        if state is not None:
            core.set_state((state["u0"], state["u1"], state["u2"]), state["phi"], float(state["t"]),
                           int(state["step"]))
        else:
            ux = np.broadcast_to(cfg["fbc"][0][0].velocity(grid.faces(0))[0], grid.shape)
            u0 = bd.make_fill(grid, cfg["fbc"])((jnp.asarray(ux), jnp.zeros(grid.shape), jnp.zeros(grid.shape)))
            core.set_state(tuple(np.asarray(a) for a in u0))
        last = hist["flow"][-1] if hist["flow"] else None
        steady = False
        while time.perf_counter() - tic < budget:
            ta = time.perf_counter()
            core.advance(chunk)
            adv = time.perf_counter() - ta
            st = core.stages()
            p = 0.5 * st["phi1"] + st["phi2"]
            dp = (float(p[i0][fluid[i0]].mean()) - float(p[i1][fluid[i1]].mean())) / cfg["dt"]
            hh = core.history(1)
            ts = core.time_state()
            row = {"t": ts["t"], "dp": dp, "iters": [int(hh["iters1"][0]), int(hh["iters2"][0])],
                   "wall_s": time.perf_counter() - tic, "steps": chunk, "ms_per_step": 1e3 * adv / chunk,
                   "ns_per_cell_step": 1e9 * adv / chunk / float(np.prod(grid.shape))}
            hist["flow"].append(row)
            print("H5 flow", nc, row, flush=True)
            if not np.isfinite(dp):
                break
            if last is not None and abs(dp - last["dp"]) / abs(dp) < 1e-5 and row["t"] >= 2.0 * length:
                steady = True
                break
            last = row
        u, phi = core.state()
        ts = core.time_state()
        if not steady:
            _save(ckpt, phase="flow", u0=u[0], u1=u[1], u2=u[2], phi=phi, t=ts["t"], step=ts["step"])
            json.dump(hist, open(hist_path, "w"), indent=1)
            return {"nc": nc, "phase": "flow", "resume": True, "history": hist}
        st = core.stages()
        pnd = (0.5 * np.asarray(st["phi1"]) + np.asarray(st["phi2"])) / cfg["dt"]
        pr = measure_pressure(cfg, pnd)
        np.savez(os.path.join(out_dir, tag + "_pressure.npz"), **pr)
        hist["flow_steady"] = True
        hist["pressure"] = {k: v for k, v in pr.items() if np.ndim(v) == 0}
        u = tuple(np.asarray(a) for a in u)
        del core
        state = {"phase": "heat", "u0": u[0], "u1": u[1], "u2": u[2], "T": np.zeros(grid.shape)}
        _save(ckpt, **state)
        json.dump(hist, open(hist_path, "w"), indent=1)
    u = (state["u0"], state["u1"], state["u2"])
    temp = h3d.Heat3D(grid, cfg["tbc"], cfg["th"], cfg["dt"], velocity=u, scheme="limited", tol=1e-9)
    t0 = state["T"]
    if init and not hist["heat"]:      # no temperature step yet: start from a coarser grid's steady temperature
        t0 = temperature_from(cfg, init)
        hist["heat_init"] = init
        print("H5 temperature from", init, flush=True)
    temp.set_state(t0)
    keys = ("T_base_max", "T_hot_mean", "T_base_mean")
    tlast = hist["heat"][-1] if hist["heat"] else None
    tsteady = False
    while time.perf_counter() - tic < budget:
        ta = time.perf_counter()
        temp.step(chunk)
        adv = time.perf_counter() - ta
        m = measure_temperature(cfg, temp.state())
        m.update({"wall_s": time.perf_counter() - tic, "ms_per_step": 1e3 * adv / chunk,
                  "heat_iters": [int(x) for x in temp.history()[-1][[0, 3]]]})
        hist["heat"].append(m)
        print("H5 temp", nc, m, flush=True)
        if not np.isfinite(m["T_base_max"]):
            break
        if tlast is not None and max(abs(m[k] - tlast[k]) for k in keys) < 1e-4:
            tsteady = True
            break
        tlast = m
    tt = temp.state()
    if not tsteady:
        _save(ckpt, phase="heat", u0=u[0], u1=u[1], u2=u[2], T=tt)
        json.dump(hist, open(hist_path, "w"), indent=1)
        return {"nc": nc, "phase": "heat", "resume": True, "history": hist}
    final = measure_temperature(cfg, tt, u[0])
    # fields for the pictures and the comparison (float32 to keep them small)
    np.savez(os.path.join(out_dir, tag + "_fields.npz"), T=(np.asarray(tt) * cfg["t_scale"]).astype(np.float32),
             u0=np.asarray(u[0], dtype=np.float32), u1=np.asarray(u[1], dtype=np.float32),
             u2=np.asarray(u[2], dtype=np.float32), h_um=cfg["h_um"], ghost=np.asarray(g),
             cells=np.asarray(grid.cells), u_in=cfg["u_in"], t_in=T_IN)
    hist["heat_steady"] = True
    json.dump(hist, open(hist_path, "w"), indent=1)
    os.replace(ckpt, ckpt.replace("_ckpt.npz", "_ckpt_done.npz"))
    return {"nc": nc, "re": re, "shape": list(grid.shape), "cells": list(grid.cells), "h_um": cfg["h_um"],
            "dt": cfg["dt"], "u_in": cfg["u_in"], "pr": PR, "injected": heat_in, "flow_steady": True,
            "heat_steady": True, "pressure": hist.get("pressure"), "final": final,
            "flow_history": hist["flow"], "heat_history": hist["heat"], "jobs": hist["jobs"]}


# The knobs of coldplate_hotspot_3d.run (fluidcraft.harness.knobs), with the environment variables the case always read.
KNOBS = {"run": [
    Knob("grids", "ints", default=(8, 16, 32), env="FLUIDCRAFT_COLDPLATE_GRIDS", role="resolution", recorded_range=(8, 32),
         doc="cells per channel width, one run per value"),
    Knob("re", "float", default=500.0, env="FLUIDCRAFT_COLDPLATE_RE", recorded=(500.0,), regime=lambda re: {"Re": re},
         doc="Reynolds number of the channel flow"),
    Knob("budget", "float", default=7200.0, quick=300.0, env="FLUIDCRAFT_COLDPLATE_BUDGET", role="run",
         doc="seconds per grid; an unfinished run checkpoints and resumes"),
    Knob("dir", "str", default=".", env="FLUIDCRAFT_COLDPLATE_DIR", role="io", doc="output and checkpoints"),
    Knob("init", "str", default=None, optional=True, env="FLUIDCRAFT_COLDPLATE_INIT", role="numerics",
         doc="a start state from an earlier run (path)"),
]}


def run_h5(quick: bool = False, spec: dict | None = None) -> dict:
    """``spec``: values of ``KNOBS["run"]`` (``None``: the environment variables or the defaults, as before)."""
    if spec is None:
        grids = [int(s) for s in os.environ.get("FLUIDCRAFT_COLDPLATE_GRIDS", "8+16+32").replace("+", " ").split()]
        re = float(os.environ.get("FLUIDCRAFT_COLDPLATE_RE", "500"))
        budget = float(os.environ.get("FLUIDCRAFT_COLDPLATE_BUDGET", "300" if quick else "7200"))
        out_dir = os.environ.get("FLUIDCRAFT_COLDPLATE_DIR", ".")
        init = os.environ.get("FLUIDCRAFT_COLDPLATE_INIT") or None
    else:
        k = knobs.values(KNOBS["run"], spec, quick)
        grids, re, budget, out_dir, init = list(k["grids"]), k["re"], k["budget"], k["dir"], k["init"] or None
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for nc in grids:
        try:
            _, cells, ghost = layout(nc)       # before the set-up allocates: refused when it cannot fit this GPU
            capacity.require_case("coldplate-hotspot-3d", [c + 2 * g for c, g in zip(cells, ghost)],
                                  f"coldplate-hotspot-3d at {nc} cells per channel")
            with capacity.cleared("coldplate-hotspot-3d"):    # cleared: no per-object checks inside
                r = run(nc, re, budget, out_dir, init=init)
        except capacity.DoesNotFit as ex:
            r = {"nc": nc, "refused": ex.result()}
        except Exception as ex:
            import traceback
            r = {"nc": nc, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()}
        runs.append(r)
        print("H5 done", {k: r.get(k) for k in ("nc", "flow_steady", "heat_steady", "error")}, r.get("final"),
              flush=True)
    resume = any(r.get("resume") for r in runs)
    out = {"case": "H5", "host": socket.gethostname(), "runs": runs, "resume": resume,
           "passed": all(r.get("heat_steady") for r in runs) or resume}
    return _refusal(out, [(r["nc"], r["refused"]) for r in runs if "refused" in r])


def _refusal(out: dict, refused: list) -> dict:
    """``out["refused"]``: the largest refused grid's :meth:`fluidcraft.capacity.DoesNotFit.result` and the refused
    grids (``"grids"``); such a run has not passed."""
    if refused:
        out["refused"] = dict(refused[-1][1], grids=[g for g, _ in refused])
        out["passed"] = False
    return out


# --------------------------------------------------------------------------- the manufactured solution

MS_Q0, MS_A, MS_S0, MS_B, MS_K = 1.0, 0.6, 2.0, 0.5, 3.0     # flux, its ripple, source, its ripple, conductivity
MS_ASPECT = 4.0 / 3.0                                        # periodic length / height


def ms_exact(x, y, z, height: float = 1.0):
    """Steady conduction ``k lap T + s = 0`` for ``0 < y < H`` (periodic in x and z with period ``P = 4 H / 3``):
    flux ``q = q0 (1 + a cos(K x) cos(K z))`` into the bottom, ``T = 0`` at the top, source
    ``s = s0 cos(pi y / 2H) (1 + b cos(K x))``; K = 2 pi / P."""
    hh, k = height, MS_K
    kk = 2.0 * math.pi / (MS_ASPECT * hh)
    kap = math.sqrt(2.0) * kk
    m = 0.5 * math.pi / hh
    cx, cz = np.cos(kk * x), np.cos(kk * z)
    t = MS_Q0 * (hh - y) / k
    t = t + MS_Q0 * MS_A * cx * cz * np.sinh(kap * (hh - y)) / (k * kap * math.cosh(kap * hh))
    t = t + MS_S0 * np.cos(m * y) * (1.0 / (k * m * m) + MS_B * cx / (k * (m * m + kk * kk)))
    return t


def ms_parts(n: int, ghost: int | None = None):
    """Grid (y bounded with ``n`` cells; x, z periodic with ``4 n / 3``), sides and conjugate coefficients (the
    whole box solid, so the conjugate path with its source argument is the one exercised)."""
    if n % 3:
        raise ValueError("n: a multiple of 3")
    h = 1.0 / n
    m = 4 * n // 3
    g = 2 if ghost is None else ghost
    grid = Grid.bounded((m, n, m), h, periodic=(True, False, True), ghost=(0, g, 0))
    kk = 2.0 * math.pi / MS_ASPECT

    def flux(points):
        return MS_Q0 * (1.0 + MS_A * np.cos(kk * np.asarray(points[0])) * np.cos(kk * np.asarray(points[2])))

    bc = (None, (heat.Side("flux", flux), heat.Side("dirichlet", 0.0)), None)

    def solid(points):
        y = np.asarray(points[1])
        return -np.ones_like(y) - 0.0 * np.asarray(points[0]), (np.zeros_like(y), np.ones_like(y), np.zeros_like(y))

    x, y, z = grid.centres()
    src = MS_S0 * np.cos(0.5 * math.pi * y) * (1.0 + MS_B * np.cos(kk * x)) + 0.0 * z
    th = conjugate_heat.coefficients(grid, bc, solid, kf=0.5, ks=MS_K, cf=1.0, cs=1.0, source=src)
    return grid, bc, th


def manufactured(ns=(24, 48, 96), device: bool = False, tol: float = 1e-10) -> dict:
    """The steady solve on each grid against :func:`ms_exact` (max and rms error over the interior cells);
    with ``device`` the same system solved on the device (``fluidcraft.cuda.heat3d.solve_steady``). Ghost layers make
    axis 1 a multiple of 32 on the device (``n + 2 g``)."""
    rows = []
    for n in ns:
        g = 2 if not device else (32 * ((n + 4 + 31) // 32) - n) // 2
        grid, bc, th = ms_parts(n, g)
        x, y, z = grid.centres()
        exact = ms_exact(x, y, z)
        mask = np.asarray(grid.cell_mask())
        row = {"n": n, "h": grid.h, "shape": list(grid.shape)}
        t, it, rel = heat.solve_steady(grid, bc, th, tol=tol, maxiter=500)
        e = np.asarray(t)[mask] - exact[mask]
        row.update({"ref_max": float(np.abs(e).max()), "ref_rms": float(np.sqrt(np.mean(e * e))),
                    "ref_iters": int(it), "ref_residual": float(rel)})
        if device:
            from fluidcraft.cuda import heat3d as h3d
            td, itd, reld = h3d.solve_steady(grid, bc, th, tol=tol, maxiter=500)
            ed = np.asarray(td)[mask] - exact[mask]
            row.update({"dev_max": float(np.abs(ed).max()), "dev_rms": float(np.sqrt(np.mean(ed * ed))),
                        "dev_iters": int(itd), "dev_residual": float(reld),
                        "dev_ref_max": float(np.abs(np.asarray(td)[mask] - np.asarray(t)[mask]).max())})
        # the heat put in: flux part exact (the ripple sums to zero over whole periods), source part midpoint
        area = grid.lengths[0] * grid.lengths[2]
        row["flux_heat_rel"] = float(np.sum(np.where(np.asarray(_first_cells_y(grid)), np.asarray(th.source)
                                                     - _src_only(grid), 0.0)) * grid.h ** 3 / (MS_Q0 * area) - 1.0)
        row["exact_max"] = float(np.abs(exact[mask]).max())
        rows.append(row)
    out = {"case": "V2", "rows": rows}
    for key in ("ref_max", "ref_rms") + (("dev_max", "dev_rms") if device else ()):
        out[f"order_{key}"] = [math.log(rows[i][key] / rows[i + 1][key]) / math.log(rows[i]["h"] / rows[i + 1]["h"])
                               for i in range(len(rows) - 1)]
    return out


def _first_cells_y(grid):
    return heat.first_cells(grid, 1, 0)


def _src_only(grid):
    kk = 2.0 * math.pi / MS_ASPECT
    x, y, z = grid.centres()
    return np.where(np.asarray(grid.cell_mask()), MS_S0 * np.cos(0.5 * math.pi * y) * (1.0 + MS_B * np.cos(kk * x))
                    + 0.0 * z, 0.0)


CASES = {"run": run_h5}
