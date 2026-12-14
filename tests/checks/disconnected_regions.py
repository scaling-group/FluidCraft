"""MR: a fluid made of several regions that are not connected.

``N`` parallel channels between immersed fins, in 2D on the reference layer: x along the channels (plug inflow at
x = 0, convective outflow at x = L), y across (walls). One pitch is half a fin (3 cells), the channel (6 cells),
half a fin (3 cells), H7's cold plate at 6 cells per channel; ``N``
pitches side by side, so the box of ``N`` channels is ``N`` copies of the box of one. Units: the hydraulic diameter
``2 W`` (12 cells) and the inflow speed; ``Re = 500``; BDIM with the wall shift; QUICK; ``outflow="weighted"``;
the prescribed faces kept: the reference step that ``Flow3D`` follows on H7.

The live cells form ``N`` regions (:func:`fluidcraft.ref.poisson.live_regions`). The pressure problem is all-Neumann,
so it has one constant null vector per region and needs a right-hand side that sums to zero over every region.

On the reference layer (:func:`run`): the step with ``regions`` (``per_region=False``: one outflow correction for
all regions), per step the CG iterations, the residual reached and the part of the right-hand side along the
regions' constants; :func:`against_single` compares every channel with the single channel.

On the device (``MR-D``, :func:`lockstep3`, :func:`check_correct3`, :func:`device_run`): the same channels in 3D
(a floor below them, the lid the domain wall, H7's cross-section in miniature) on :class:`fluidcraft.cuda.step3d.Flow3D`
against the reference step with ``regions``.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim, ops, poisson
from fluidcraft.ref import boundary as bd
from fluidcraft.ref.grid import Grid

NC, HALF = 6, 3                    # cells across a channel and across half a fin
PITCH = NC + 2 * HALF
RE, COURANT, U_PEAK = 500.0, 0.25, 2.2
MAXITER = 200


def _ghost(n: int, least: int = 2, multiple: int = 16) -> int:
    """The fewest ghost layers (at least ``least``) with which ``n + 2 g`` is a multiple of ``multiple`` that halves
    down to an even size below 8 (``h7.coarsens_evenly``)."""
    g = least
    while True:
        s = n + 2 * g
        t = s
        while t % 2 == 0 and t >= 8:
            t //= 2
        if t % 2 == 0 and s % multiple == 0:
            return g
        g += 1


def configure(n_ch: int, nx: int = 240, amps=None, plenum: int | None = None) -> dict:
    """``n_ch`` channels of ``nx`` cells. ``amps``: the inflow speed of each channel (default 1 for all).
    ``plenum``: None, or the length in cells of an inlet plenum that joins the channels (the inflow is then
    uniform over the plenum, with the same total flux)."""
    h = 1.0 / (2 * NC)
    cells = (int(nx), PITCH * int(n_ch))
    grid = Grid.bounded(cells, h, periodic=(False, False), ghost=(_ghost(cells[0]), _ghost(cells[1])))
    chans = [((HALF + PITCH * k) * h, (HALF + PITCH * k + NC) * h) for k in range(n_ch)]
    amps = np.ones(n_ch) if amps is None else np.asarray(amps, dtype=np.float64)
    if amps.shape != (n_ch,):
        raise ValueError("one inflow factor per channel")
    nu = 1.0 / RE
    dt = COURANT * h / U_PEAK
    sigma = nu * dt / h ** 2
    y0, y1 = chans[0][0], chans[-1][1]

    def sdf(points):
        y = np.asarray(points[1], dtype=np.float64)
        best = np.full(y.shape, -np.inf)
        ny = np.zeros(y.shape)
        for a, b in chans:
            d = np.minimum(y - a, b - y)
            take = d > best
            best = np.where(take, d, best)
            ny = np.where(take, np.where(y - a <= b - y, 1.0, -1.0), ny)
        nx_ = np.zeros(y.shape)
        if plenum is not None:      # fluid for x < plenum h between the outer walls of the first and last channel
            x = np.asarray(points[0], dtype=np.float64)
            across = np.minimum(y - y0, y1 - y)
            along = plenum * h - x
            dp = np.minimum(across, along)
            take = dp > best
            best = np.where(take, dp, best)
            ny = np.where(take, np.where(across <= along, np.where(y - y0 <= y1 - y, 1.0, -1.0), 0.0), ny)
            nx_ = np.where(take, np.where(across <= along, 0.0, -1.0), nx_)
        shape = np.broadcast_shapes(np.shape(points[0]), best.shape)
        return np.broadcast_to(best, shape), (np.broadcast_to(nx_, shape), np.broadcast_to(ny, shape))

    def at_rest(points):
        return tuple(np.zeros_like(np.asarray(points[0], dtype=np.float64)) for _ in points)

    def overlap(c, lo, hi):
        return np.clip((np.minimum(c + 0.5 * h, hi) - np.maximum(c - 0.5 * h, lo)) / h, 0.0, 1.0)

    def inflow(points):
        y = np.asarray(points[1], dtype=np.float64)
        if plenum is None:
            ux = sum(am * overlap(y, a, b) for am, (a, b) in zip(amps, chans))
        else:
            ux = overlap(y, y0, y1) * float(np.sum(amps) * NC) / (PITCH * (n_ch - 1) + NC)
        ux = np.broadcast_to(ux, np.broadcast_shapes(np.shape(points[0]), np.shape(ux)))
        return (ux, np.zeros_like(ux))

    bc = ((bd.Side("inflow", inflow), bd.Side("outflow", speed=1.0)), (bd.Side("wall"), bd.Side("wall")))
    imm = bdim.measure(grid, sdf, at_rest, 1.0, sigma)
    return {"grid": grid, "bc": bc, "imm": imm, "nu": nu, "dt": dt, "sigma": sigma, "h": h, "n_ch": int(n_ch),
            "nx": int(nx), "chans": chans, "amps": amps, "inflow": inflow, "plenum": plenum, "sdf": sdf}


def initial(cfg: dict):
    grid = cfg["grid"]
    ux = np.broadcast_to(cfg["inflow"](grid.faces(0))[0], grid.shape)
    return bd.make_fill(grid, cfg["bc"])((jnp.asarray(ux), jnp.zeros(grid.shape)))


# --------------------------------------------------------------------------- the runs

def _channel_fields(cfg, u):
    """Per channel: the two velocity components on the interior cells of its pitch (the single channel's box)."""
    grid = cfg["grid"]
    g = grid.ghost
    out = []
    for k in range(cfg["n_ch"]):
        sl = (slice(g[0], g[0] + grid.cells[0] + 1), slice(g[1] + PITCH * k, g[1] + PITCH * (k + 1)))
        out.append(tuple(np.asarray(c)[sl] for c in u))
    return out


def run(n_ch: int, nx: int = 240, steps: int = 60, tol: float = 1e-6, per_region: bool = True,
        compatible: bool = False, amps=None, plenum: int | None = None,
        maxiter: int = MAXITER, log=None, convection: str = "quick") -> dict:
    """``steps`` steps from the plug inflow. ``per_region``: the step with ``regions`` (False: the step as it was).
    ``compatible``: the CG also projects every region's constant out (off: the device's solve).
    ``convection``: the scheme. QUICK takes the central scheme within three cells of every side of the domain
    (:func:`fluidcraft.ref.boundary.edge_convection`), and the single channel's box has its sides three cells from the
    channel's walls, so under QUICK the single channel is not exactly the discrete problem of a channel between
    whole fins; under "central" it is.
    Returns per step the CG iterations of the two solves, the residual reached and ``region_rhs``, the norm of the
    right-hand side's part along the regions' constants over the norm of the right-hand side; ``converged``: every
    solve reached ``tol``; ``dp``: per channel, the pressure difference between its first and last column;
    ``channels``: the velocity per channel (numpy; not for JSON)."""
    cfg = configure(n_ch, nx, amps, plenum)
    grid, imm, dt, h = cfg["grid"], cfg["imm"], cfg["dt"], cfg["h"]
    mu = bd.poisson_weights(imm, grid)
    regions = poisson.live_regions(mu)
    labels, count = regions
    lab = jnp.asarray(labels)
    live = lab > 0
    cells = np.array([float((labels == k).sum()) for k in range(1, count + 1)])
    precond = poisson.make_preconditioner(mu, h, "mg", grid.periodic)
    lib = bd.make_bounded_immersed_step(grid, cfg["nu"], dt, cfg["bc"], convection=convection, tol=tol, maxiter=maxiter,
                                        outflow="weighted", prescribed="kept", compatible=compatible and per_region,
                                        regions=regions if per_region else None)
    apply = poisson.weighted_operator(mu, h)

    @jax.jit
    def step(u, phi):
        u2, phi2, st = lib(u, phi, imm, precond)
        info = []
        for mixed, x in ((st["mixed1"], st["phi1"]), (st["mixed2"], st["phi2"])):
            rhs = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
            bn = jnp.sqrt(ops.fixed_sum(rhs * rhs))
            bn = jnp.where(bn > 0.0, bn, 1.0)
            res = rhs - apply(x)
            if compatible and per_region and count > 1:
                res = poisson.region_projection(labels, count)(res)   # the residual the CG measures
            sums = poisson.region_sums(rhs, lab, count)
            info.append(jnp.stack([jnp.sqrt(ops.fixed_sum(res * res)) / bn,
                                   jnp.sqrt(jnp.sum(sums * sums / jnp.asarray(cells))) / bn]))
        return u2, phi2, st["iterations"], jnp.stack(info), 0.5 * st["phi1"] + st["phi2"]

    u, phi = initial(cfg), jnp.zeros(grid.shape)
    rows, p = [], None
    tic = time.perf_counter()
    for n in range(int(steps)):
        u, phi, it, info, p = step(u, phi)
        info = np.asarray(info)
        row = {"step": n + 1, "iters": [int(v) for v in np.asarray(it)], "relres": [float(v) for v in info[:, 0]],
               "region_rhs": [float(v) for v in info[:, 1]]}
        rows.append(row)
        if log is not None and (n < 3 or (n + 1) % 20 == 0):
            log(row)
        if not np.all(np.isfinite(info)):
            break
    p = np.asarray(p) / dt
    g = grid.ghost
    i0, i1 = g[0], g[0] + grid.cells[0] - 1
    dp = []
    for k in range(cfg["n_ch"]):
        rows_k = slice(g[1] + PITCH * k, g[1] + PITCH * (k + 1))
        m0, m1 = labels[i0, rows_k] > 0, labels[i1, rows_k] > 0
        dp.append(float(p[i0, rows_k][m0].mean() - p[i1, rows_k][m1].mean()))
    its = np.array([r["iters"] for r in rows])
    worst = max(max(r["relres"]) for r in rows)
    chans = _channel_fields(cfg, u)
    spread = max(max(float(np.max(np.abs(a - b))) for a, b in zip(c, chans[0])) for c in chans)
    inner = None      # the largest difference between two channels that both lie between whole fins
    if cfg["n_ch"] >= 4:
        inner = max(max(float(np.max(np.abs(a - b))) for a, b in zip(c, chans[1])) for c in chans[1:-1])
    return {"n_ch": int(n_ch), "nx": int(nx), "shape": list(grid.shape), "regions": count, "tol": tol,
            "convection": convection, "inner_channel_spread": inner,
            "per_region": bool(per_region), "compatible": bool(compatible and per_region),
            "plenum": plenum, "amps": [float(a) for a in cfg["amps"]], "steps": len(rows),
            "iters_first_step": rows[0]["iters"], "iters_max": int(its.max()), "iters_mean": float(its.mean()),
            "iters_last10_mean": float(its[-10:].mean()), "worst_relres": float(worst),
            "converged": bool(np.isfinite(worst) and worst <= tol * (1.0 + 1e-9) and int(its.max()) < maxiter),
            "region_rhs_max": float(max(max(r["region_rhs"]) for r in rows)),
            "region_rhs_last": rows[-1]["region_rhs"], "dp": dp, "channel_spread": spread,
            "seconds": time.perf_counter() - tic, "history": rows, "channels": chans}


def against_single(multi: dict, single: dict) -> dict:
    """Every channel of ``multi`` against the single channel ``single`` of the same grid: the largest velocity
    difference (the inflow speed is 1) and the largest relative difference of the pressure drop."""
    ref = single["channels"][0]
    du = max(max(float(np.max(np.abs(a - b))) for a, b in zip(c, ref)) for c in multi["channels"])
    if "dp" not in single:
        return {"velocity": du}
    dp1 = single["dp"][0]
    return {"velocity": du, "dp": max(abs(d - dp1) for d in multi["dp"]) / abs(dp1)}


# --------------------------------------------------------------------------- the device (3D)

FLOOR, HEIGHT = 4, 8               # cells of base below the channels and of channel height (the lid is the wall)
FP64_TOL = 1e-12


def configure3(n_ch: int, nx: int = 48, amps=None) -> dict:
    """``n_ch`` channels in 3D: x along (``nx`` cells), y up (a floor of FLOOR cells, the channels HEIGHT cells high
    up to the lid), z across (the pitches of :func:`configure`). Stored sizes as the device wants them (axis 0 a
    multiple of 64, axes 1 and 2 of 32)."""
    h = 1.0 / (2 * NC)
    cells = (int(nx), FLOOR + HEIGHT, PITCH * int(n_ch))
    ghost = tuple(_ghost(n, 2, m) for n, m in zip(cells, (64, 32, 32)))
    grid = Grid.bounded(cells, h, periodic=(False, False, False), ghost=ghost)
    chans = [((HALF + PITCH * k) * h, (HALF + PITCH * k + NC) * h) for k in range(n_ch)]
    amps = np.ones(n_ch) if amps is None else np.asarray(amps, dtype=np.float64)
    yb = FLOOR * h
    nu = 1.0 / RE
    dt = COURANT * h / U_PEAK
    sigma = nu * dt / h ** 2

    def sdf(points):
        y = np.asarray(points[1], dtype=np.float64)
        z = np.asarray(points[2], dtype=np.float64)
        y, z = np.broadcast_arrays(y, z)
        best = np.full(y.shape, -np.inf)
        ny = np.zeros(y.shape)
        nz = np.zeros(y.shape)
        for a, b in chans:               # h7.channels_sdf: rectangles y > yb, a < z < b, open to the lid
            dy, d1, d2 = y - yb, z - a, b - z
            inside = (dy > 0.0) & (d1 > 0.0) & (d2 > 0.0)
            oz = np.maximum(np.maximum(a - z, z - b), 0.0)
            oy = np.maximum(yb - y, 0.0)
            r = np.sqrt(oz * oz + oy * oy)
            d = np.where(inside, np.minimum(dy, np.minimum(d1, d2)), -r)
            rs = np.where(r > 0.0, r, 1.0)
            in_ny = np.where(dy <= np.minimum(d1, d2), 1.0, 0.0)
            in_nz = np.where(in_ny > 0.0, 0.0, np.where(d1 <= d2, 1.0, -1.0))
            out_ny = np.where(r > 0.0, oy / rs, 1.0)
            out_nz = np.where(r > 0.0, np.where(z < a, oz, -oz) / rs, 0.0)
            take = d > best
            best = np.where(take, d, best)
            ny = np.where(take, np.where(inside, in_ny, out_ny), ny)
            nz = np.where(take, np.where(inside, in_nz, out_nz), nz)
        shape = np.broadcast_shapes(np.shape(points[0]), best.shape)
        return (np.broadcast_to(best, shape), (np.zeros(shape), np.broadcast_to(ny, shape), np.broadcast_to(nz, shape)))

    def at_rest(points):
        return tuple(np.zeros_like(np.asarray(points[0], dtype=np.float64)) for _ in points)

    def overlap(c, lo, hi):
        return np.clip((np.minimum(c + 0.5 * h, hi) - np.maximum(c - 0.5 * h, lo)) / h, 0.0, 1.0)

    def inflow(points):
        y = np.asarray(points[1], dtype=np.float64)
        z = np.asarray(points[2], dtype=np.float64)
        ux = overlap(y, yb, np.inf) * sum(am * overlap(z, a, b) for am, (a, b) in zip(amps, chans))
        ux = np.broadcast_to(ux, np.broadcast_shapes(np.shape(points[0]), np.shape(ux)))
        return (ux, np.zeros_like(ux), np.zeros_like(ux))

    bc = ((bd.Side("inflow", inflow), bd.Side("outflow", speed=1.0)), (bd.Side("wall"), bd.Side("wall")),
          (bd.Side("wall"), bd.Side("wall")))
    imm = bdim.measure(grid, sdf, at_rest, 1.0, sigma)
    ux = np.broadcast_to(inflow(grid.faces(0))[0], grid.shape)
    u0 = bd.make_fill(grid, bc)((jnp.asarray(ux), jnp.zeros(grid.shape), jnp.zeros(grid.shape)))
    return {"grid": grid, "bc": bc, "imm": imm, "nu": nu, "dt": dt, "sigma": sigma, "h": h, "n_ch": int(n_ch),
            "nx": int(nx), "chans": chans, "amps": amps, "u0": u0}


def _without_region_means(a, labels, count):
    """``a`` on the live cells with the mean of every region removed (the potential is fixed up to these)."""
    out = np.zeros(a.shape)
    for k in range(1, count + 1):
        m = labels == k
        out[m] = a[m] - a[m].mean()
    return out


def check_correct3(n_ch: int = 3, weighted: bool = True, seed: int = 0) -> dict:
    """The device's outflow correction of a random field against the reference's ``correct`` with ``regions``."""
    from fluidcraft.cuda import step3d as c3

    cfg = configure3(n_ch)
    grid, imm = cfg["grid"], cfg["imm"]
    regions = bd.regions_of(imm, grid)
    mode = "weighted" if weighted else "live"
    core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["bc"], convection="quick", outflow=mode, imm=imm,
                     mg_dtype=np.float64)
    rng = np.random.default_rng(seed)
    u = tuple(rng.standard_normal(grid.shape) for _ in range(3))
    live = jnp.asarray(regions[0] > 0)
    _, correct = bd.make_outflow(grid, cfg["bc"])
    ref = correct(tuple(jnp.asarray(a) for a in u), live, imm.mu0 if weighted else None, regions=regions)
    dev = core.correct(u)
    diff = max(float(np.max(np.abs(np.asarray(a) - b))) for a, b in zip(ref, dev))
    moved = max(float(np.max(np.abs(np.asarray(a) - b))) for a, b in zip(ref, u))
    return {"n_ch": n_ch, "mode": mode, "regions": int(regions[1]), "device_regions": None if core.regions is None
            else int(core.regions[1]), "max_diff": diff, "largest_shift": moved,
            "passed": bool(core.regions is not None and core.regions[1] == regions[1] and diff <= 1e-13 and moved > 0.0)}


def lockstep3(n_ch: int = 3, steps: int = 8, nx: int = 48, amps=None) -> dict:
    """The device step by step against the reference step with ``regions`` (the general criterion of
    Velocity and potential to FP64_TOL, the potential with the mean of every region
    removed, the CG iterations equal, a repeated run bit for bit)."""
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cases.common.box_flow_3d import state_hash

    cfg = configure3(n_ch, nx, amps)
    grid, bc, nu, dt, imm, u0 = (cfg[k] for k in ("grid", "bc", "nu", "dt", "imm", "u0"))
    regions = bd.regions_of(imm, grid)
    labels, count = regions
    step = bd.make_bounded_immersed_step(grid, nu, dt, bc, convection="quick", tol=1e-10, outflow="weighted",
                                         prescribed="kept", regions=regions)
    approx = poisson.make_preconditioner(bd.poisson_weights(imm, grid), grid.h, "mg", grid.periodic)
    jstep = jax.jit(lambda u_, p_: step(u_, p_, imm, precond=approx))
    u, phi, ref = u0, jnp.zeros(grid.shape), []
    for _ in range(steps):
        u, phi, st = jstep(u, phi)
        ref.append((tuple(np.asarray(a) for a in u), np.asarray(phi), [int(k) for k in np.asarray(st["iterations"])]))
    core = c3.Flow3D(grid, nu, dt, bc, convection="quick", outflow="weighted", imm=imm, mg_dtype=np.float64)
    core.set_state(tuple(np.asarray(a) for a in u0))
    rows = []
    for k in range(steps):
        core.advance(1)
        du_, dp_ = core.state()
        ru, rp, rits = ref[k]
        scale = max(float(np.max(np.abs(a))) for a in ru)
        a_, b_ = _without_region_means(dp_, labels, count), _without_region_means(rp, labels, count)
        hist = core.history(1)
        rows.append({"step": k + 1, "u_rel": max(float(np.max(np.abs(x - y))) for x, y in zip(du_, ru)) / scale,
                     "phi_rel": float(np.max(np.abs(a_ - b_))) / max(float(np.max(np.abs(b_))), 1e-300),
                     "iters": [int(hist["iters1"][0]), int(hist["iters2"][0])], "ref_iters": rits})
    first = state_hash(*core.state())
    core.set_state(tuple(np.asarray(a) for a in u0))
    core.advance(steps)
    repeat = state_hash(*core.state()) == first
    out = {"n_ch": n_ch, "shape": list(grid.shape), "regions": count,
           "device_regions": None if core.regions is None else int(core.regions[1]), "steps": steps, "rows": rows,
           "u_rel_max": max(r["u_rel"] for r in rows), "phi_rel_max": max(r["phi_rel"] for r in rows),
           "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows), "repeat_bitwise": bool(repeat)}
    out["passed"] = bool(out["u_rel_max"] <= FP64_TOL and out["phi_rel_max"] <= FP64_TOL and out["iterations_equal"]
                         and repeat and out["device_regions"] == (count if count > 1 else None))
    return out


def device_run(n_ch: int, nx: int = 240, steps: int = 200, cg_mode: str = "compute", amps=None, regions="auto",
               mg_dtype="auto", staged: bool = False) -> dict:
    """``steps`` steps on the device from the plug inflow (production settings: the compute tolerance, the float32
    V-cycle with the float64 fallback). Per step the CG iterations of both solves; the final velocity per channel.
    ``regions=None``: the single correction (the step as it was); a solve that stops above the accepted residual
    ends the run (``stalled``). ``staged`` (H7's buffers; the float64 V-cycle): after every step the stage fields
    are read back and ``region_rhs`` is measured as in :func:`run`, the part of each projection's right-hand side
    along the regions' constants over its norm."""
    from fluidcraft.cuda import step3d as c3

    cfg = configure3(n_ch, nx, amps)
    grid = cfg["grid"]
    core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["bc"], convection="quick", outflow="weighted", imm=cfg["imm"],
                     cg_mode=cg_mode, mg_dtype=mg_dtype, regions=regions,
                     **({"buffers": "staged"} if staged else {}))
    core.set_state(tuple(np.asarray(a) for a in cfg["u0"]))
    labels, count = bd.regions_of(cfg["imm"], grid)
    cells = np.array([float((labels == k).sum()) for k in range(1, count + 1)])
    its, rel, rrhs, stalled = [], [], [], None
    tic = time.perf_counter()
    for n in range(int(steps)):
        try:
            core.advance(1)
        except c3.CGStagnation as e:
            stalled = {"step": n + 1, "message": str(e)[:300]}
        if staged:   # also of the step that stalled: its right-hand sides are what the solves were given
            st = core.stages()
            row = []
            for name in ("mixed1", "mixed2"):
                m = st[name]
                div = sum(np.roll(m[d], -1, axis=d) - m[d] for d in range(3)) / grid.h
                div = np.where(labels > 0, div, 0.0)
                sums = np.array([div[labels == k].sum() for k in range(1, count + 1)])
                row.append(float(np.sqrt(np.sum(sums * sums / cells)) / max(np.sqrt(np.sum(div * div)), 1e-300)))
            rrhs.append(row)
        if stalled is not None:
            break
        hh = core.history(1)
        its.append([int(hh["iters1"][0]), int(hh["iters2"][0])])
        rel.append([float(hh["relres1"][0]), float(hh["relres2"][0])])
    seconds = time.perf_counter() - tic
    u, phi = core.state()
    g = grid.ghost
    chans = []
    for k in range(n_ch):
        sl = (slice(g[0], g[0] + grid.cells[0] + 1), slice(g[1], g[1] + grid.cells[1]),
              slice(g[2] + PITCH * k, g[2] + PITCH * (k + 1)))
        chans.append(tuple(np.asarray(c)[sl] for c in u))
    a = np.array(its) if its else np.zeros((1, 2), dtype=int)
    return {"n_ch": n_ch, "nx": nx, "shape": list(grid.shape), "cg_mode": cg_mode, "mg": core.mg_mode,
            "regions": None if core.regions is None else int(core.regions[1]), "steps": len(its), "stalled": stalled,
            "iters_first_step": its[0] if its else None, "iters_max": int(a.max()), "iters_mean": float(a.mean()),
            "iters_last10_mean": float(a[-10:].mean()), "worst_relres": float(np.max(rel)) if rel else None,
            "fallbacks": len(core.fallbacks), "accepted_stops": len(core.cg.events),
            "accepted_first": core.cg.events[0] if core.cg.events else None,
            "region_rhs_first": rrhs[0] if rrhs else None, "region_rhs_last": rrhs[-1] if rrhs else None,
            "region_rhs_max": float(np.max(rrhs)) if rrhs else None,
            "ms_per_step": 1e3 * seconds / max(len(its), 1), "history": its, "region_rhs": rrhs, "channels": chans}
