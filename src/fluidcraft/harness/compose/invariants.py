"""Conservation checks of the L2 modules, computed by the judge from the fields of a step.

Each check takes the composition's ``context()`` (:mod:`fluidcraft.harness.compose.lockstep`), the fields before and
after one step, and returns ``{"value": number}`` or ``{"value": None, "na": reason}`` when its preconditions do
not hold. The thresholds are in the judge-side table (``fluidcraft/harness/gates/compose.json``, ``invariants``).

* ``divergence`` (the flow core): ``max |D u| h / U`` over the live cells, ``D`` the reference's cell divergence
  (:func:`fluidcraft.ref.ops.divergence`), ``U`` the largest velocity component of the same field. The projection
  makes it zero to the CG tolerance.
* ``heat_balance`` (the temperature): in a closed box (every flow side a wall or a slip side, every temperature
  side a given flux, no held cell) the heat content ``h^3 sum c T`` over the free cells changes in one step by
  exactly ``dt h^3 sum S``, the sources including the heat of the flux sides (:func:`fluidcraft.ref.heat.coefficients`
  turns a side flux into a source of the cells next to it; the boundary faces then carry no conduction and the
  normal velocity there is zero). The value is the difference over ``dt h^3 sum |S|``.
* ``stops`` (hinged rigid bodies): the largest excursion of a hinge angle beyond its stops.
"""

from __future__ import annotations

import numpy as np


def _div(u, h: float) -> np.ndarray:
    return sum(np.roll(np.asarray(u[d]), -1, axis=d) - np.asarray(u[d]) for d in range(len(u))) / h


def divergence(ctx: dict, prev: dict, cur: dict) -> dict:
    u = cur.get("u")
    live = cur.get("live")
    if u is None or live is None:
        return {"value": None, "na": "the twin gives no velocity 'u' or no live-cell mask 'live'"}
    h = float(ctx["grid"].h)
    d = _div(u.data, h)[np.asarray(live.data, dtype=bool)]
    scale = max(float(np.max(np.abs(np.asarray(c)))) for c in u.data)
    if scale == 0.0:
        return {"value": 0.0, "u_max": 0.0}
    return {"value": float(np.max(np.abs(d))) * h / scale if d.size else 0.0, "u_max": scale}


def _closed(ctx: dict):
    fbc, tbc, th = ctx.get("fbc"), ctx.get("tbc"), ctx.get("th")
    if fbc is None or tbc is None or th is None:
        return "the context gives no fbc, tbc or th"
    for sides in fbc:
        if sides is not None and any(s.kind not in ("wall", "slip") for s in sides):
            return "a flow side lets fluid through (open box)"
    for sides in tbc:
        if sides is not None and any(s.kind != "flux" for s in sides):
            return "a temperature side is not a given flux (open box)"
    if bool(np.any(np.asarray(th.held))):
        return "held cells (an isothermal body) exchange heat"
    return None


def heat_balance(ctx: dict, prev: dict, cur: dict) -> dict:
    why = _closed(ctx)
    if why:
        return {"value": None, "na": why}
    if "T" not in cur or "T" not in prev:
        return {"value": None, "na": "the twin gives no temperature 'T'"}
    th = ctx["th"]
    free = np.asarray(th.free, dtype=bool)
    cap = np.asarray(th.cap, dtype=np.float64)
    src = np.asarray(th.source, dtype=np.float64)
    vol = float(ctx["grid"].h) ** 3
    dt = float(ctx["dt"])
    e0 = vol * float(np.sum(np.where(free, cap * np.asarray(prev["T"].data), 0.0)))
    e1 = vol * float(np.sum(np.where(free, cap * np.asarray(cur["T"].data), 0.0)))
    q = vol * float(np.sum(np.where(free, src, 0.0)))
    gross = vol * float(np.sum(np.where(free, np.abs(src), 0.0)))
    if gross == 0.0:
        return {"value": None, "na": "no heat source or side flux"}
    return {"value": abs((e1 - e0) - dt * q) / (dt * gross), "heat_in": dt * q, "change": e1 - e0}


def stops(ctx: dict, prev: dict, cur: dict) -> dict:
    lim = ctx.get("limits")
    th = cur.get("theta")
    if lim is None or th is None:
        return {"value": None, "na": "no hinged bodies (no limits or no 'theta')"}
    a = np.asarray(th.data, dtype=np.float64).ravel()
    worst = 0.0
    for x, (lo, hi) in zip(a, lim):
        worst = max(worst, (lo - x) if lo is not None else 0.0, (x - hi) if hi is not None else 0.0)
    return {"value": float(worst)}


CHECKS = {"divergence": divergence, "heat_balance": heat_balance, "stops": stops}


def evaluate(name: str, ctx: dict, prev: dict, cur: dict) -> dict:
    fn = CHECKS.get(name)
    if fn is None:
        return {"value": None, "na": f"no check {name!r}"}
    try:
        return fn(ctx, prev, cur)
    except Exception as ex:  # reported, judged as a failed check
        return {"value": None, "error": f"{type(ex).__name__}: {ex}"}
