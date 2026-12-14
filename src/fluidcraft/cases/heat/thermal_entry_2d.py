"""H1: thermal entry of the plane channel against an exact entry solution.

Fully developed parabolic flow between two plates a distance ``H = 2 b`` apart
(mean speed ``U``, hydraulic diameter ``D_h = 2 H``); the walls are at a given
temperature or carry a given heat flux. ``Re = U D_h / nu = 100`` and
``Pr = 0.7`` and 7, so ``Pe = U D_h / alpha`` is 70 and 700. Units ``H = U = 1``.

The exact solution, axial conduction included (``eta = y / b`` from the
mid-plane, ``xi = x / b``, ``Pe_b = U b / alpha = Pe / 4``, ``w = 1 - eta^2``):
every decaying mode is ``Y(eta) exp(-mu xi)`` with

    Y'' + (mu^2 + (3/2) Pe_b mu w) Y = 0,   Y'(0) = 0,   mu > 0,

and ``Y(1) = 0`` (isothermal walls) or ``Y'(1) = 0`` (flux walls). The
``mu^2`` term is the axial conduction, so no large Peclet number is assumed.
:func:`modes` finds the modes by shooting (RK4) to rounding.

* isothermal walls at ``T_w = 1``: ``T = 1 - (Y_1 e^{-mu_1 xi} + B Y_2 e^{-mu_2 xi}) / (1 + B)``;
* flux walls with ``q b / k = 1``: ``T = xi / Pe_b + theta(eta) - theta_b + B Z_1 e^{-mu_1 xi}``
  with ``theta = (3/4) eta^2 - eta^4 / 8`` (``theta'' = (3/2) w``, ``theta'(1) = 1``; the
  axial gradient ``1 / Pe_b`` is uniform, so this part holds for any Peclet number).

Both are exact for every ``x >= 0`` when the fluid enters with the profile at
``xi = 0``; that profile is the inflow condition of the run (not a uniform
temperature: with axial conduction the uniform inflow has no closed series,
and its classical series is not a solution of the equation at Pe = 70). The
second mode makes the local Nusselt number ``Nu = q_w D_h / (k (T_w - T_b))``
(``T_b`` the velocity-weighted mean) fall along the channel towards the fully
developed value, as in the classical entry problem:

* isothermal: ``Nu = -4 (Y_1'(1) e_1 + B Y_2'(1) e_2) / (Y_1b e_1 + B Y_2b e_2)``, limit
  ``4 |Y_1'(1)| / Y_1b`` (7.5407 without axial conduction);
* flux: ``Nu = 4 / (17/35 + B (Z_1(1) - Z_1b) e_1)``, limit ``140 / 17``.

The local Nusselt number is compared with the exact one at the stations
``x / (D_h Pe)`` of ``STATIONS``; at the last one the entry part has died out
and the value is the fully developed one. The error of the temperature field
is taken up to one channel height behind the last station: the outflow
condition (zero gradient) is not the exact solution's, whose flux-wall form
keeps rising along the channel, and it leaves an error layer of thickness
``alpha / U`` at the outlet that a finer grid only resolves (the
maximum error of the flux wall at Pe = 70 grew with the grid, 5.4e-3, 7.6e-3,
8.5e-3, while every station converged).

Three ways to hold the walls and the flow:

* ``domain``: the walls are sides of the domain, the velocity is the parabola;
* ``immersed``: the walls are immersed plane bodies off the grid lines (the
  gap is ``ny - 0.29`` cells, the lower wall 3.37 cells above the edge of the
  periodic direction), the velocity is the parabola between the true walls;
* ``bdim``: the same walls, and the velocity is the steady state of the
  immersed Heun step (mixing of :mod:`fluidcraft.ref.bdim`, second stage "once")
  under the uniform force of the exact Poiseuille flow, at the time step of
  the temperature run, with or without the wall shift. The flow does not
  depend on x, so the weighted projection has nothing to do and the profile
  is computed on a strip eight cells long. The exact solution above is then
  the solution for a slightly different velocity profile.

Wall heat of the isothermal case: the discrete wall flux of the scheme (the
conduction flux through the boundary faces, or the heat rate of the held
cells of a column).
"""

from __future__ import annotations

import functools
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim, heat, ops, stepper
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import heat_runs

H, U = 1.0, 1.0
B_HALF = 0.5 * H
RE = 100.0
NU = U * 2.0 * H / RE
STATIONS = (0.005, 0.01, 0.02, 0.04, 0.08)
TAIL = 6.0                 # channel heights between the last station and the outflow
COURANT = 0.25
EXPLICIT_SAFETY = 0.5      # share of the explicit conduction limit an explicit run takes (convection needs the rest)
SIGMA_MAX = 0.2            # nu dt / h^2 of the flow step (as B13, B2)
GAP_OFFSET = 0.29          # the immersed gap is ny - 0.29 cells
WALL_OFFSET = 3.37         # cells between the lower edge of the box and the lower wall
PAD = 8                    # cells added to ny across the channel for the two solid slabs
AMPLITUDE = {"isothermal": -0.3, "flux": 0.5}     # B, the share of the second mode at the inflow
NU_FLUX = 140.0 / 17.0
MODES = ("domain", "immersed", "bdim")
SHOOT = 8000


# ----------------------------------------------------------------------------- exact solution

def _shoot(mu: float, peb: float, n: int = SHOOT):
    """RK4 for ``Y'' = -(mu^2 + 1.5 peb mu (1 - eta^2)) Y`` from ``Y(0) = 1, Y'(0) = 0``; ``(eta, Y, Y')``."""
    c0, c1 = mu * mu, 1.5 * peb * mu
    eta = np.linspace(0.0, 1.0, n + 1)
    ys, zs = np.empty(n + 1), np.empty(n + 1)
    y, z, d = 1.0, 0.0, 1.0 / n
    ys[0], zs[0] = y, z
    for k in range(n):
        e = eta[k]
        em = e + 0.5 * d
        ee = e + d
        g0, gm, g1 = c0 + c1 * (1.0 - e * e), c0 + c1 * (1.0 - em * em), c0 + c1 * (1.0 - ee * ee)
        k1y, k1z = z, -g0 * y
        k2y, k2z = z + 0.5 * d * k1z, -gm * (y + 0.5 * d * k1y)
        k3y, k3z = z + 0.5 * d * k2z, -gm * (y + 0.5 * d * k2y)
        k4y, k4z = z + d * k3z, -g1 * (y + d * k3y)
        y += d * (k1y + 2.0 * k2y + 2.0 * k3y + k4y) / 6.0
        z += d * (k1z + 2.0 * k2z + 2.0 * k3z + k4z) / 6.0
        ys[k + 1], zs[k + 1] = y, z
    return eta, ys, zs


def _simpson(f, d):
    return d / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum())


@functools.lru_cache(maxsize=None)
def modes(peclet: float, kind: str, count: int) -> tuple:
    """The first ``count`` decaying modes at ``Pe = U D_h / alpha``: ``Y(1) = 0`` ("isothermal") or ``Y'(1) = 0`` ("flux").

    Each mode is a dict with ``mu``, the profile on ``eta`` (``y``), its wall
    value ``y1`` and wall slope ``dy1``, and its velocity-weighted mean ``yb``.
    """
    peb = peclet / 4.0
    which = 1 if kind == "isothermal" else 2

    def end(mu, n):
        return _shoot(mu, peb, n)[which][-1]

    out, lo = [], 0.05 / peb
    sign = math.copysign(1.0, end(lo, 400))
    while len(out) < count:
        hi = lo * 1.03
        if math.copysign(1.0, end(hi, 400)) == sign:
            lo = hi
            continue
        a, b, sa = lo, hi, math.copysign(1.0, end(lo, SHOOT))
        for _ in range(200):
            mid = 0.5 * (a + b)
            if math.copysign(1.0, end(mid, SHOOT)) == sa:
                a = mid
            else:
                b = mid
            if b - a < 1e-14 * b:
                break
        mu = 0.5 * (a + b)
        eta, y, z = _shoot(mu, peb)
        yb = _simpson(1.5 * (1.0 - eta * eta) * y, 1.0 / SHOOT)
        out.append({"mu": mu, "eta": eta, "y": y, "y1": float(y[-1]), "dy1": float(z[-1]), "yb": float(yb)})
        lo, sign = hi, -sign
    return tuple(out)


def isothermal_limit(peclet: float) -> dict:
    """Fully developed Nusselt number between isothermal plates, axial conduction included."""
    m = modes(float(peclet), "isothermal", 1)[0]
    return {"peclet": peclet, "mu": m["mu"], "nusselt": 4.0 * abs(m["dy1"]) / m["yb"]}


def _theta(eta):
    return 0.75 * eta**2 - eta**4 / 8.0


THETA_B = 0.75 * (1.5 * (1.0 / 3.0 - 1.0 / 5.0)) - (1.5 * (1.0 / 5.0 - 1.0 / 7.0)) / 8.0      # mean of theta weighted by 1.5 w


def exact_solution(peclet: float, wall: str) -> dict:
    """``{"field": T(x, eta), "nusselt": Nu(x), "limit": Nu at infinity, ...}`` of the entry solution of the docstring."""
    peb = peclet / 4.0
    amp = AMPLITUDE[wall]
    if wall == "isothermal":
        m1, m2 = modes(float(peclet), "isothermal", 2)
        norm = 1.0 + amp

        def field(x, eta):
            e = np.abs(eta)
            xi = x / B_HALF
            return 1.0 - (np.interp(e, m1["eta"], m1["y"]) * np.exp(-m1["mu"] * xi)
                          + amp * np.interp(e, m2["eta"], m2["y"]) * np.exp(-m2["mu"] * xi)) / norm

        def nusselt(x):
            xi = np.asarray(x) / B_HALF
            e1, e2 = np.exp(-m1["mu"] * xi), np.exp(-m2["mu"] * xi)
            return -4.0 * (m1["dy1"] * e1 + amp * m2["dy1"] * e2) / (m1["yb"] * e1 + amp * m2["yb"] * e2)

        return {"field": field, "nusselt": nusselt, "limit": 4.0 * abs(m1["dy1"]) / m1["yb"],
                "mu": [m1["mu"], m2["mu"]], "wall_value": 1.0, "amplitude": amp}
    (z1,) = modes(float(peclet), "flux", 1)

    def field(x, eta):
        e = np.abs(eta)
        xi = x / B_HALF
        return xi / peb + _theta(np.minimum(e, 1.0)) - THETA_B + amp * np.interp(e, z1["eta"], z1["y"]) * np.exp(-z1["mu"] * xi)

    def nusselt(x):
        xi = np.asarray(x) / B_HALF
        return 4.0 / (17.0 / 35.0 + amp * (z1["y1"] - z1["yb"]) * np.exp(-z1["mu"] * xi))

    return {"field": field, "nusselt": nusselt, "limit": NU_FLUX, "mu": [z1["mu"]], "amplitude": amp,
            "wall_value": None}


# ----------------------------------------------------------------------------- set-up

def _parabola_mean(y0, y1, a: float, gap: float):
    """Mean over ``[y0, y1]`` of the parabola of mean speed ``U`` between ``a`` and ``a + gap`` (zero outside)."""
    def prim(y):
        e = np.clip((y - a) / gap, 0.0, 1.0)
        return 6.0 * U * gap * (e * e / 2.0 - e ** 3 / 3.0)
    return (prim(y1) - prim(y0)) / (y1 - y0)


def channel_sdf(a: float, gap: float):
    """Signed distance to the two walls ``y = a`` and ``y = a + gap``, positive in the gap."""
    def sdf(points):
        y = np.asarray(points[1])
        lower, upper = y - a, a + gap - y
        zero = np.zeros_like(y)
        return np.minimum(lower, upper), (zero, np.where(lower < upper, 1.0, -1.0))
    return sdf


def bdim_profile(ny: int, h: float, a: float, dt: float, wall_shift: bool, decay_times: float = 12.0) -> dict:
    """Steady velocity of the immersed Heun step between the two walls under the Poiseuille force.

    A periodic strip of 8 by ``ny + PAD`` cells; ``u_x`` depends on y only, so
    its discrete divergence vanishes and the weighted projection of the step
    would return it unchanged: the stage is ``mix`` of the predictor, and the
    second stage is :func:`fluidcraft.ref.stepper.corrector_input` ("once").
    Returns the profile on the x-faces (one value per row) and its numbers.
    The convection term of this flow vanishes identically (``u_x`` depends on y
    only, ``u_y = 0``), so the profile does not depend on the momentum scheme.
    """
    grid = Grid((8, ny + PAD), h)
    sigma = NU * dt / h**2
    sdf = channel_sdf(a, H)
    imm = bdim.measure(grid, sdf, lambda p: (np.zeros_like(p[0]), np.zeros_like(p[0])), 1.0,
                       sigma if wall_shift else None)
    rhs = stepper.make_rhs(h, NU)
    force = 12.0 * NU * U / H**2
    steps = int(math.ceil(decay_times * H**2 / (math.pi**2 * NU) / dt))

    def step(_, u):
        r0 = rhs(u)
        f1 = (u[0] + dt * (r0[0] + force), u[1] + dt * r0[1])
        u1 = bdim.mix(f1, imm, h)
        r1 = rhs(u1)
        mixed, _ = stepper.corrector_input(u, u1, (r1[0] + force, r1[1]), dt, imm, h)
        return mixed

    y = grid.faces(0)[1]
    u0 = (jnp.asarray(_parabola_mean(y - 0.5 * h, y + 0.5 * h, a, H)), jnp.zeros(grid.shape))
    u = jax.jit(lambda v: jax.lax.fori_loop(0, steps, step, v))(u0)
    last = step(0, u)
    profile = np.asarray(u[0])[0]
    return {"profile": profile, "sigma": sigma, "steps": steps,
            "bulk": float(profile.sum() * h / H),
            "steady_change": float(jnp.max(jnp.abs(last[0] - u[0]))),
            "max_divergence": float(jnp.max(jnp.abs(ops.divergence(u, h)))),
            "max_uy": float(jnp.max(jnp.abs(u[1]))),
            "wall_shift_cells": bdim.wall_offset_cells(sigma, 1.0) if wall_shift else None}


def configure(ny: int, prandtl: float, wall: str, mode: str, wall_shift: bool = True) -> dict:
    if mode not in MODES or wall not in ("isothermal", "flux"):
        raise ValueError((mode, wall))
    alpha = NU / prandtl
    peclet = U * 2.0 * H / alpha
    stations = [s * peclet * 2.0 * H for s in STATIONS]
    length = stations[-1] + TAIL * H
    if mode == "domain":
        h = H / ny
        nx = 8 * int(math.ceil(length / h / 8.0))
        grid = Grid.bounded((nx, ny), h)
        a = 0.0
    else:
        h = H / (ny - GAP_OFFSET)
        nx = 8 * int(math.ceil(length / h / 8.0))
        grid = Grid.bounded((nx, ny + PAD), h, periodic=(False, True))
        a = WALL_OFFSET * h
    dt = COURANT * h / (1.5 * U)
    explicit = mode == "domain" or wall == "flux"
    if mode == "bdim":
        dt = min(dt, SIGMA_MAX * h**2 / NU)
    return {"ny": ny, "prandtl": prandtl, "wall": wall, "mode": mode, "wall_shift": bool(wall_shift) and mode == "bdim",
            "alpha": alpha, "peclet": peclet, "x_stations": stations, "length": nx * h, "h": h, "nx": nx, "a": a,
            "grid": grid, "dt": dt, "conduction": "explicit" if explicit else "implicit"}


def build(cfg: dict, scheme: str, tol: float = 1e-10):
    """``(step, th, u, measure, dt, exact, extra)`` of one configuration."""
    grid, h, a, alpha, wall, mode = cfg["grid"], cfg["h"], cfg["a"], cfg["alpha"], cfg["wall"], cfg["mode"]
    exact = exact_solution(cfg["peclet"], wall)
    mid = a + B_HALF
    value = 1.0 if wall == "isothermal" else alpha / B_HALF          # wall temperature, or the flux with q b / k = 1
    inflow = heat.Side("dirichlet", lambda p: exact["field"](0.0, (np.asarray(p[1]) - mid) / B_HALF))
    outflow = heat.Side("outflow")
    extra = {}
    if mode == "domain":
        side = heat.Side("dirichlet" if wall == "isothermal" else "flux", value)
        bc = ((inflow, outflow), (side, side))
        bodies = ()
    else:
        bc = ((inflow, outflow), None)
        bodies = (heat.Body(wall, channel_sdf(a, H), value),)
    th = heat.coefficients(grid, bc, kf=alpha, bodies=bodies)
    dt = cfg["dt"]
    if cfg["conduction"] == "explicit":
        dt = min(dt, EXPLICIT_SAFETY * heat.explicit_limit(grid, th))
    y = grid.faces(0)[1]
    if mode == "bdim":
        flow = bdim_profile(cfg["ny"], h, a, dt, cfg["wall_shift"])
        row = flow.pop("profile")
        extra["flow"] = flow
        ux = np.broadcast_to(row[None, :], grid.shape).copy()
    else:
        ux = _parabola_mean(y - 0.5 * h, y + 0.5 * h, a, H)
    u = (jnp.asarray(ux), jnp.zeros(grid.shape))
    step = heat.make_step(grid, bc, th, dt, scheme, conduction=cfg["conduction"], tol=tol, precond="jacobi",
                          courant=COURANT)
    op = heat.make_operators(grid, bc, th, scheme, COURANT)
    gx, k = grid.ghost[0], alpha
    cols = slice(gx, gx + cfg["nx"])
    x = (np.arange(cfg["nx"]) + 0.5) * h
    weight = np.asarray(0.5 * (u[0] + jnp.roll(u[0], -1, axis=0)))[cols]
    inside = np.asarray(grid.cell_mask())[cols]
    weight = np.where(inside, weight, 0.0)
    held = np.asarray(th.held)[cols]
    first = [heat.first_cells(grid, 1, s)[cols] for s in (0, 1)] if mode == "domain" else None
    yc = grid.centres()[1][cols]
    reference = exact["field"](x[:, None], (yc - mid) / B_HALF)
    wall_distance = np.minimum(yc - a, a + H - yc)
    before_outflow = (x <= cfg["x_stations"][-1] + H)[:, None]
    fluid = inside & np.asarray(th.free)[cols] & (wall_distance >= (0.0 if mode == "domain" else h)) & before_outflow
    # cells whose centre lies in the fluid, for the extrema (band cells inside a flux wall hold the
    # continuation of the profile into the wall, which is no temperature of the fluid)
    in_fluid = np.zeros(grid.shape, dtype=bool)
    in_fluid[cols] = inside & np.asarray(th.free)[cols] & (wall_distance >= 0.0)
    extra["in_fluid"] = jnp.asarray(in_fluid)

    def measure(t):
        """Bulk temperature, wall heat or wall temperature and Nusselt number of every column; the field error."""
        tn = np.asarray(t)[cols]
        tb = (weight * tn).sum(axis=1) / weight.sum(axis=1)
        if wall == "isothermal":
            if mode == "domain":
                f = np.asarray(op["conduction_flux"](t)[1])
                gy = grid.ghost[1]
                q = 0.5 * (f[cols, gy] - f[cols, gy + cfg["ny"]])        # mean heat flux into the fluid
            else:
                res = np.asarray(op["residual"](t, u))[cols]
                q = -0.5 * h * np.where(held, res, 0.0).sum(axis=1)
            out = {"x": x, "tb": tb, "q": q, "nu": q * 2.0 * H / (k * (value - tb))}
        else:
            if mode == "domain":
                tw = 0.5 * sum((tn * m).sum(axis=1) for m in first) + value * h / (2.0 * k)
            else:
                tw = 0.5 * (heat.sample(grid, t, (x, np.full_like(x, a)))
                            + heat.sample(grid, t, (x, np.full_like(x, a + H))))
            out = {"x": x, "tb": tb, "tw": tw, "nu": value * 2.0 * H / (k * (tw - tb))}
        out["field_error"] = heat_runs.norms((tn - reference)[fluid])
        out["difference"] = np.where(fluid, tn - reference, np.nan)
        return out

    return step, th, u, measure, dt, exact, extra


def at_stations(cfg: dict, m: dict) -> list:
    return [float(np.interp(xs, m["x"], m["nu"])) for xs in cfg["x_stations"]]


def simulate(ny: int, prandtl: float, wall: str, mode: str, wall_shift: bool = True, scheme: str = "limited",
             t_max_flush: float = 8.0, chunk_time: float = 2.0, steady: float = 1e-8, out_dir=None,
             tag: str = "", log=None) -> dict:
    cfg = configure(ny, prandtl, wall, mode, wall_shift)
    grid = cfg["grid"]
    step, th, u, measure, dt, exact, extra = build(cfg, scheme)
    want = [float(exact["nusselt"](xs)) for xs in cfg["x_stations"]]
    per_chunk = int(math.ceil(chunk_time / dt))
    run = heat_runs.march(step, per_chunk, extra.pop("in_fluid"))
    gx = grid.ghost[0]
    x_all = (np.arange(grid.shape[0]) - gx + 0.5) * cfg["h"]
    eta_all = (grid.centres()[1] - cfg["a"] - B_HALF) / B_HALF
    # start from the exact field of the inflow plane carried along the channel (any start would do)
    t = jnp.asarray(exact["field"](np.maximum(x_all, 0.0)[:, None] * 0.0, eta_all))
    now, steps, met, prev, stopped, lo, hi, cg = 0.0, 0, 0, None, "t_max", math.inf, -math.inf, 0
    history = []
    t_max = t_max_flush * cfg["length"] / U
    t_min = 1.5 * cfg["length"] / U
    start = time.perf_counter()
    while now < t_max - 1e-9:
        t, _, clo, chi, iters = jax.block_until_ready(run(t, u, u, now, dt))
        now += per_chunk * dt
        steps += per_chunk
        lo, hi, cg = min(lo, float(clo)), max(hi, float(chi)), max(cg, int(iters))
        values = at_stations(cfg, measure(t))
        history.append([now] + values)
        if not np.all(np.isfinite(values)):
            stopped = "not finite"
            break
        if prev is not None:
            change = max(abs(a - b) / abs(a) for a, b in zip(values, prev))
            met = met + 1 if change <= steady else 0
        prev = values
        if met >= 3 and now >= t_min:
            stopped = "steady"
            break
    seconds = time.perf_counter() - start
    m = measure(t)
    values = at_stations(cfg, m)
    stride = max(1, cfg["nx"] // 400)
    x_star = m["x"] / (2.0 * H * cfg["peclet"])
    # bounds of the exact field over the channel, for the extrema of the run
    bounds = exact["field"](np.concatenate([[0.0], m["x"]])[:, None], np.linspace(-1.0, 1.0, 201)[None, :])
    row = {k: cfg[k] for k in ("ny", "prandtl", "wall", "mode", "wall_shift", "alpha", "peclet", "x_stations",
                               "length", "h", "nx", "conduction")}
    row.update({"dt": dt, "courant": dt * 1.5 * U / cfg["h"], "fourier": cfg["alpha"] * dt / cfg["h"] ** 2,
                "scheme": scheme, "limiter_beta": heat.limiter_bound(COURANT) if scheme == "limited" else None,
                "stored": list(grid.shape), "t_end": now, "steps": steps, "stopped": stopped,
                "seconds": seconds, "ms_per_step": 1e3 * seconds / max(steps, 1), "cg_max": cg,
                "stations": list(STATIONS), "nusselt": values, "nusselt_exact": want,
                "error": [v / w - 1.0 for v, w in zip(values, want)], "nusselt_limit": exact["limit"],
                "mu": exact["mu"], "amplitude": exact["amplitude"],
                "field_error": m["field_error"],
                "last_change": (max(abs(a - b) / abs(a) for a, b in zip(history[-1][1:], history[-2][1:]))
                                if len(history) > 1 else None),
                "below_exact_minimum": float(bounds.min()) - lo, "above_exact_maximum": hi - float(bounds.max()),
                "finite": bool(np.all(np.isfinite(values))), "history": history[-40:],
                "curve": {"x_star": x_star[::stride].tolist(), "nu": m["nu"][::stride].tolist(),
                          "nu_exact": exact["nusselt"](m["x"][::stride]).tolist(), "tb": m["tb"][::stride].tolist()},
                **extra})
    if log is not None:
        log(f"h1 {mode}{'+shift' if row['wall_shift'] else ''} {wall} Pr={prandtl:g} ny={ny}: errors "
            + " ".join(f"{100 * e:+.4f}%" for e in row["error"])
            + f" field l2 {m['field_error']['l2']:.2e} {stopped} t={now:.0f} {row['ms_per_step']:.2f} ms/step cg {cg} "
              f"extrema {row['below_exact_minimum']:.1e} {row['above_exact_maximum']:.1e}")
    if out_dir is not None and tag:
        keep = slice(0, min(cfg["nx"], int(round(12.0 * H / cfg["h"]))))
        cols = slice(gx, gx + cfg["nx"])
        dist = channel_sdf(cfg["a"], H)(grid.centres())[0][cols] if mode != "domain" else None
        arrays = {"T": np.asarray(t)[cols][keep], "difference": m["difference"][keep], "h": cfg["h"],
                  "meta": np.array(f"H1 {mode}, {wall} walls, Pr {prandtl:g}, {ny} cells across (first 12 heights)")}
        if dist is not None:
            arrays["sdf"] = dist[keep]
        heat_runs.save_field(out_dir, tag, **arrays)
    return row
