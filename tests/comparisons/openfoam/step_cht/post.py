#!/usr/bin/env python3
"""Summaries of the OpenFOAM runs of the step over a conducting slab (cases of make_case.py).

    post.py case <case directory> --out <directory>

writes ``<case name>.json`` (the numbers) and ``<case name>.npz`` (the arrays behind them) from
the fields the solver wrote in ASCII and the cell centres written by ``writeCellCentres``.
Nothing is sampled or interpolated by OpenFOAM: the cell values are sorted into (row, column)
arrays by their centres.

Definitions (lengths in channel heights H, h = H / 2, theta = (T - T_in) / (T_w - T_in)):

* wall shear: the solver's own, u of the first cell over half a cell height; x0, x1 are its
  sign changes on the lower wall (corner eddy, reattachment), x2, x3 on the upper wall
  (separation, reattachment), linear between cell centres. ``*_quadratic`` uses
  (9 u1 - u2) / (3 dy), the wall slope of the parabola through the wall and two cells.
* Nu(x) = -d theta / dy at the interface on the fluid side = (theta_w - theta_1) / (dy / 2), the
  flux the discrete energy equation uses; theta_w is the interface value of the coupled
  condition. Mean Nu: the mean over the interface faces (uniform), i.e. (1/30) int Nu dx.
* extremes: the vertex of the parabola through the extreme face value and its two neighbours.
* stations x/h = 0, 2, .., 60 lie on cell faces: the mean of the two neighbouring face centres;
  the two ends by quadratic extrapolation from the three nearest face centres.
* profiles at x = 6 h, 14 h, 30 h: the mean of the two neighbouring cell columns, linear in y
  between cell centres, with the wall, interface and bottom values at their places.
* heat balance: (1 / (Re Pr)) int Nu dx against the sum of flux times theta over the outlet plus the
  heat conducted out through the inlet (theta = 0 is held there).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

LENGTH = 30.0
STATIONS_T = [float(m) for m in range(31)]            # x / H; x / h = 0, 2, .., 60
STATIONS_NU = [float(m) for m in range(1, 30)]        # x / h = 2, .., 58
PROFILES_X = [3.0, 7.0, 15.0]                         # x / h = 6, 14, 30
PROFILES_Y = [0.5 - 0.1 * m for m in range(31)]       # y / h = 1.0, 0.8, .., -5.0


# ---------------------------------------------------------------- OpenFOAM ASCII fields

_KIND = re.compile(r"\s*(uniform|nonuniform)\s+")
_LIST = re.compile(r"List<(\w+)>\s*(\d+)\s*\(")
_UNIFORM = re.compile(r"\(([^)]*)\)|([^;\s]+)")
_VECTOR_END = re.compile(r"\)\s*\)")
_VALUE = re.compile(r"(?<![A-Za-z])value(?=\s)")


def read_list(text: str, pos: int):
    """The value after ``internalField`` or ``value`` at ``pos``: a float, a 3-vector or an array."""
    m = _KIND.match(text, pos)
    if m.group(1) == "uniform":
        u = _UNIFORM.match(text, m.end())
        return np.array(u.group(1).split(), dtype=float) if u.group(1) is not None else float(u.group(2))
    lm = _LIST.match(text, m.end())
    kind, count, start = lm.group(1), int(lm.group(2)), lm.end()
    if kind == "scalar":
        return np.array(text[start:text.index(")", start)].split(), dtype=float)
    if count == 0:
        return np.zeros((0, 3))
    end = _VECTOR_END.search(text, start).end()
    return np.array(text[start:end].replace("(", " ").replace(")", " ").split(), dtype=float).reshape(count, 3)


class Field:
    def __init__(self, path: Path):
        self.text = path.read_text()
        self.internal = read_list(self.text, self.text.index("internalField") + len("internalField"))

    def patch(self, name: str):
        start = re.compile(r"\n\s*" + re.escape(name) + r"\s*\{").search(self.text, self.text.index("boundaryField"))
        end = self.text.index("\n    }", start.end())
        value = _VALUE.search(self.text, start.end(), end)
        return None if value is None else read_list(self.text, value.end())


def times(case: Path) -> list:
    found = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.]+", d.name) and float(d.name) > 0]
    return sorted(found, key=lambda d: float(d.name))


def case_info(case: Path) -> dict:
    out = {}
    for token in (case / "case.txt").read_text().split():
        if "=" in token:
            key, value = token.split("=", 1)
            out[key] = value
    return out


def residuals(log: Path, names: tuple) -> dict:
    """Initial residual of the first solve of each variable in every iteration."""
    pattern = re.compile(r"Solving for (\w+), Initial residual = (\S+), Final residual = (\S+), No Iterations (\d+)")
    out = {name: [] for name in names}
    seen = set()
    with log.open() as handle:
        for line in handle:
            if line.startswith("Time = "):
                seen = set()
                continue
            m = pattern.search(line)
            if m and m.group(1) in out and m.group(1) not in seen:
                seen.add(m.group(1))
                out[m.group(1)].append(float(m.group(2)))
    return out


def grid(cx: np.ndarray, cy: np.ndarray, rows: int):
    """Order that sorts cells into (row = y, column = x), and the centre coordinates."""
    order = np.lexsort((cx, np.round(cy, 9)))     # rows first; the centres of one row differ by round-off
    x = cx[order].reshape(rows, -1)
    y = cy[order].reshape(rows, -1)
    if np.abs(x - x[0]).max() > 1e-9 or np.abs(y - y[:, :1]).max() > 1e-9:
        raise SystemExit("the cells do not form rows and columns")
    return order, x[0].copy(), y[:, 0].copy()


# ---------------------------------------------------------------- small numerics

def crossings(x: np.ndarray, f: np.ndarray, rising: bool) -> list:
    """Zeros of f (linear between samples) where it goes from - to + (rising) or + to -."""
    a, b = f[:-1], f[1:]
    sel = (a < 0) & (b > 0) if rising else (a > 0) & (b < 0)
    idx = np.nonzero(sel)[0]
    return [float(x[i] - f[i] * (x[i + 1] - x[i]) / (f[i + 1] - f[i])) for i in idx]


def wall_lengths(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    """x0, x1 from the wall shear of the lower wall, x2, x3 from the upper wall (None: no such point)."""
    down, up = crossings(x, lower, False), crossings(x, lower, True)
    x1 = up[-1] if up else None
    x0 = down[0] if down and x1 is not None and down[0] < x1 else None
    sep, att = crossings(x, upper, False), crossings(x, upper, True)
    x2 = sep[0] if sep else None
    x3 = att[-1] if att and x2 is not None and att[-1] > x2 else None
    return {"x0": x0, "x1": x1, "x2": x2, "x3": x3}


def vertex(x: np.ndarray, f: np.ndarray, i: int) -> tuple:
    """Vertex (position, value) of the parabola through samples i - 1, i, i + 1 (uniform x)."""
    if i == 0 or i == len(f) - 1:
        return float(x[i]), float(f[i])
    a, b, c = f[i - 1], f[i], f[i + 1]
    denom = a - 2.0 * b + c
    if denom == 0.0:
        return float(x[i]), float(b)
    s = 0.5 * (a - c) / denom
    return float(x[i] + s * (x[1] - x[0])), float(b - 0.25 * (a - c) * s)


def at_faces(f: np.ndarray, per_unit: int, stations: list) -> list:
    """f on face centres (i + 1/2) / per_unit, evaluated at integer x (faces between two centres)."""
    out = []
    for xs in stations:
        i = int(round(xs * per_unit))
        if i == 0:
            out.append(float((15.0 * f[0] - 10.0 * f[1] + 3.0 * f[2]) / 8.0))
        elif i == len(f):
            out.append(float((15.0 * f[-1] - 10.0 * f[-2] + 3.0 * f[-3]) / 8.0))
        else:
            out.append(float(0.5 * (f[i - 1] + f[i])))
    return out


def rel(new, old):
    if new is None or old is None:
        return None
    return float(abs(new - old) / abs(new)) if new != 0 else float(abs(new - old))


# ---------------------------------------------------------------- one flow case

def flow_numbers(u: np.ndarray, x: np.ndarray, dy: float) -> dict:
    out = wall_lengths(x, u[0], u[-1])
    quad = wall_lengths(x, 9.0 * u[0] - u[1], 9.0 * u[-1] - u[-2])
    out.update({key + "_quadratic": value for key, value in quad.items()})
    return out


def post_flow(case: Path, out: Path) -> None:
    info = case_info(case)
    n, re_ = int(info["n"]), float(info["re"])
    steps = times(case)
    last = steps[-1]
    order, x, y = grid(Field(last / "Cx").internal, Field(last / "Cy").internal, n)
    dy = 1.0 / n
    history = []
    for step in steps[-2:]:
        vel = Field(step / "U").internal[order]
        u = vel[:, 0].reshape(n, -1)
        history.append((step.name, flow_numbers(u, x, dy)))
    v = vel[:, 1].reshape(n, -1)
    numbers = history[-1][1]
    psi = np.zeros((n + 1, u.shape[1]))
    psi[1:] = np.cumsum(u, axis=0) * dy
    res = residuals(case / "log.simpleFoam", ("Ux", "Uy", "p"))
    change = {key: rel(numbers[key], history[0][1][key]) for key in ("x0", "x1", "x2", "x3")} if len(history) > 1 else {}
    summary = {
        "kind": "flow", "case": case.name, "n": n, "re": re_, "div": info["div"], "cells": int(u.size),
        "iterations": len(res["Ux"]), "relax": float(info["relax"]), "np": int(info["np"]),
        "times": [h[0] for h in history],
        "lengths_over_H": numbers,
        "lengths_over_h": {key: (None if value is None else 2.0 * value) for key, value in numbers.items()},
        "relative_change_between_writes": change,
        "initial_residuals_last": {key: (value[-1] if value else None) for key, value in res.items()},
        "inlet_flux_first_column": float(u[:, 0].sum() * dy),
        "outlet_flux": float(u[:, -1].sum() * dy),
        "psi_min": float(psi.min()), "psi_max": float(psi.max()),
        "u_min": float(u.min()), "v_abs_max": float(np.abs(v).max()),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case.name}.json").write_text(json.dumps(summary, indent=1))
    stride = max(1, len(res["Ux"]) // 4000)
    np.savez_compressed(out / f"{case.name}.npz", x=x, y=y, psi=psi.astype(np.float32),
                        shear_lower=u[0] / (0.5 * dy), shear_upper=-u[-1] / (0.5 * dy),
                        res_ux=np.array(res["Ux"][::stride]), res_uy=np.array(res["Uy"][::stride]),
                        res_p=np.array(res["p"][::stride]), res_stride=stride)
    print(json.dumps({k: summary[k] for k in ("case", "lengths_over_h", "relative_change_between_writes",
                                              "initial_residuals_last")}))


# ---------------------------------------------------------------- one energy case

def interface_numbers(theta_w: np.ndarray, theta_1: np.ndarray, x: np.ndarray, dy: float, conjugate: bool) -> dict:
    nu = (theta_w - theta_1) / (0.5 * dy)
    i = int(np.argmax(nu))
    x_nu, nu_max = vertex(x, nu, i)
    out = {"nu_mean": float(nu.mean()), "nu_max": nu_max, "nu_max_x_over_h": 2.0 * x_nu}
    if conjugate:
        j = int(np.argmin(theta_w))
        x_t, t_min = vertex(x, theta_w, j)
        out.update({"theta_min": t_min, "theta_min_x_over_h": 2.0 * x_t})
    return out


def post_cht(case: Path, out: Path) -> None:
    info = case_info(case)
    n, re_, pr = int(info["n"]), float(info["re"]), float(info["pr"])
    t_in, t_wall = float(info["t_in"]), float(info["t_wall"])
    conjugate = info["k"] != "inf"
    dy = 1.0 / n
    steps = times(case)
    last = steps[-1]

    def theta(values):
        return (values - t_in) / (t_wall - t_in)

    order, x, y = grid(Field(last / "fluid" / "Cx").internal, Field(last / "fluid" / "Cy").internal, n)
    nx = len(x)
    cx_field, cy_field = Field(last / "fluid" / "Cx"), Field(last / "fluid" / "Cy")
    face_order = np.argsort(cx_field.patch("interface"))
    history = []
    for step in steps[-2:]:
        field = Field(step / "fluid" / "T")
        th = theta(field.internal[order].reshape(n, nx))
        wall = field.patch("interface")
        th_w = theta(wall[face_order]) if isinstance(wall, np.ndarray) else np.full(nx, theta(wall))
        history.append((step.name, interface_numbers(th_w, th[0], x, dy, conjugate)))
    numbers = history[-1][1]
    nu = (th_w - th[0]) / (0.5 * dy)

    # heat balance: what enters through the interface against what the flow carries out
    phi_out = Field(case / "0" / "fluid" / "phi").patch("outlet")
    rows = np.rint((cy_field.patch("outlet") + 0.5) / dy - 0.5).astype(int)
    carried = float((phi_out * th[rows, -1]).sum())
    entered = float(nu.mean() * LENGTH / (re_ * pr))
    # the inlet holds theta = 0, so a little heat is conducted out through it: (theta_1 - 0) / (dx / 2) per face
    inlet = float(th[y > 0, 0].sum() / (0.5 * dy) * dy / (re_ * pr))

    arrays = {"x": x, "y": y, "theta_w": th_w, "nu": nu, "theta_fluid": th.astype(np.float32)}
    if conjugate:
        s_order, sx, sy = grid(Field(last / "solid" / "Cx").internal, Field(last / "solid" / "Cy").internal, n)
        th_s = theta(Field(last / "solid" / "T").internal[s_order].reshape(n, nx))
        arrays.update({"y_solid": sy, "theta_solid": th_s.astype(np.float32)})
        # flux continuity as the solver sees it: k (theta_s1 - theta_w) / delta_s against (theta_w - theta_f1) / delta_f
        delta_s = -0.5 - sy[-1]
        nu_solid = float(info["k"]) * (th_s[-1] - th_w) / delta_s
        flux_mismatch = float(np.abs(nu_solid - nu).max() / np.abs(nu).max())
    profiles = {}
    for xs in PROFILES_X:
        i = int(round(xs * n))
        column = 0.5 * (th[:, i - 1] + th[:, i])
        if conjugate:
            solid = 0.5 * (th_s[:, i - 1] + th_s[:, i])
            yy = np.concatenate(([-2.5], sy, [-0.5], y, [0.5]))
            tt = np.concatenate(([1.0], solid, [0.5 * (th_w[i - 1] + th_w[i])], column, [column[-1]]))
        else:
            yy = np.concatenate(([-0.5], y, [0.5]))
            tt = np.concatenate(([1.0], column, [column[-1]]))
        ys = [v for v in PROFILES_Y if v >= yy[0] - 1e-12]
        profiles[f"x_over_h_{2.0 * xs:g}"] = {"y_over_h": [round(2.0 * v, 10) for v in ys],
                                               "theta": [float(v) for v in np.interp(ys, yy, tt)]}
    res = residuals(case / "log.chtMultiRegionSimpleFoam", ("h",))
    change = {key: rel(numbers[key], history[0][1][key]) for key in numbers if not key.endswith("x_over_h")} \
        if len(history) > 1 else {}
    summary = {
        "kind": "cht", "case": case.name, "n": n, "re": re_, "pr": pr, "k": info["k"], "div": info["div"],
        "cells_fluid": int(th.size), "cells_solid": int(th.size) if conjugate else 0,
        "flow_from": info.get("flow_from"), "flow_time": info.get("flow_time"),
        "iterations": len(res["h"]), "times": [h[0] for h in history],
        **numbers,
        "relative_change_between_writes": change,
        "initial_residual_h_last": res["h"][-1] if res["h"] else None,
        "initial_residual_h_history": res["h"],
        "heat_entered": entered, "heat_carried_out": carried, "heat_conducted_out_inlet": inlet,
        "heat_balance_relative": float(abs(entered - carried - inlet) / abs(entered)),
        "theta_fluid_min": float(th.min()), "theta_fluid_max": float(th.max()),
        "stations_x_over_h": [2.0 * v for v in STATIONS_T],
        "theta_w_stations": at_faces(th_w, n, STATIONS_T),
        "nu_stations_x_over_h": [2.0 * v for v in STATIONS_NU],
        "nu_stations": at_faces(nu, n, STATIONS_NU),
        "profiles": profiles,
    }
    if conjugate:
        summary.update({"interface_flux_mismatch_relative": flux_mismatch,
                        "solid_first_cell": float(delta_s * 2.0), "theta_solid_min": float(th_s.min())})
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case.name}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / f"{case.name}.npz", **arrays)
    keys = ("case", "nu_mean", "nu_max", "nu_max_x_over_h", "theta_min", "theta_min_x_over_h",
            "relative_change_between_writes", "initial_residual_h_last", "heat_balance_relative")
    print(json.dumps({k: summary.get(k) for k in keys}))


# ---------------------------------------------------------------- the two-layer check

def post_layer(case: Path, out: Path) -> None:
    info = case_info(case)
    k = float(info["k"])
    t_in, t_wall = float(info["t_in"]), float(info["t_wall"])
    last = times(case)[-1]
    exact_w = k / (1.0 + k)
    worst = 0.0
    for region in ("fluid", "solid"):
        y = Field(last / region / "Cy").internal
        th = (Field(last / region / "T").internal - t_in) / (t_wall - t_in)
        exact = exact_w * (1.0 - 2.0 * y) if region == "fluid" else exact_w + (exact_w - 1.0) * 2.0 * y
        worst = max(worst, float(np.abs(th - exact).max()))
    walls = {}
    for region in ("fluid", "solid"):
        wall = (Field(last / region / "T").patch("interface") - t_in) / (t_wall - t_in)
        walls[region] = [float(np.min(wall)), float(np.max(wall))]
    wall_error = max(abs(v - exact_w) for pair in walls.values() for v in pair)
    res = residuals(case / "log.chtMultiRegionSimpleFoam", ("h",))
    summary = {"kind": "layer", "case": case.name, "k": k, "flow": info["flow"], "theta_w_exact": exact_w,
               "theta_w_fluid_side_min_max": walls["fluid"], "theta_w_solid_side_min_max": walls["solid"],
               "theta_w_error": float(wall_error), "cell_error_max": worst,
               "iterations": len(res["h"]), "initial_residual_h_last": res["h"][-1] if res["h"] else None,
               "mesh": {key: info[key] for key in ("nx", "ny_fluid", "ny_solid", "ratio_solid")}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case.name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("case")
    one.add_argument("case", type=Path)
    one.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    kind = case_info(args.case)["kind"]
    {"flow": post_flow, "cht": post_cht, "layer": post_layer}[kind](args.case, args.out)


if __name__ == "__main__":
    main()
