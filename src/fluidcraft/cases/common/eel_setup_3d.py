"""The 3D eel in a box: its setup (grid, swimmer, measures), the run settings and their names, the state hashes and
comparisons, and the lock-step rule. Shared by the 3D swimming cases and the checks of the moving-body step."""

from __future__ import annotations

import hashlib
import os

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import swimmer3d, fringe, ops
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.bodies import eel_reference_3d


NU, PERIOD, LENGTH = eel_reference_3d.NU, eel_reference_3d.PERIOD, eel_reference_3d.LENGTH


WEAK = 1e-6


def _hash(arrays) -> str:
    out = hashlib.sha256()
    for a in arrays:
        out.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return out.hexdigest()


def _cmp(dev, ref, thresholds=(1e-12, 1e-9)) -> dict:
    dev, ref = np.asarray(dev, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    if dev.shape != ref.shape:
        return {"shape_mismatch": [list(dev.shape), list(ref.shape)]}
    d = np.abs(dev - ref)
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    out = {"max_abs": float(d.max()) if d.size else 0.0, "ref_max": scale, "size": int(d.size),
           "rel": float(d.max() / scale) if scale > 0.0 and d.size else 0.0}
    for th in thresholds:
        out[f"count_gt_{th:g}"] = int(np.count_nonzero(d > th))
    return out


B9_NAMES = {"graph": "curvature", "atan": "angle", "arcsin": "arcsin"}     # K4's names of eel_reference_3d.MIDLINES


B5_NAMES = {"type10": "type10", "arcsin": "inextensible"}                  # K4's names of the kinematics of b5.eel


def midline_name(gait: str, midline: str | None = None) -> str | None:
    """The midline construction of a run by K4's name: the given one, else the default of its case
    (``eel_reference_3d.DEFAULT_MIDLINE`` for carling, ``fluidcraft.geometry.swimmers2d.DEFAULT_KINEMATICS`` for B5); ``None`` for kern_fast, which has one."""
    if gait == "carling":
        names = B9_NAMES
        default = eel_reference_3d.DEFAULT_MIDLINE
    elif gait == "B5":
        from fluidcraft.geometry import swimmers2d

        names = B5_NAMES
        default = swimmers2d.DEFAULT_KINEMATICS
    else:
        if midline is not None:
            raise ValueError(f"midline={midline!r}: {gait} has one construction")
        return None
    if midline is None:
        return {v: k for k, v in names.items()}[default]
    if midline not in names:
        raise ValueError(f"the midline of {gait} must be one of {tuple(names)}, got {midline!r}")
    return midline


def swimmer(gait: str, w_t: float | None = None, midline: str | None = None):
    """The B9 swimmer; ``w_t`` replaces the tail half width of the profile (a diagnostic variant);
    ``midline`` (carling only) names the construction: ``graph`` (curvature of the graph), ``arcsin`` (inextensible,
    the lateral displacement at arc length ``s``) or ``atan``; ``None`` is the default of ``b9.b9a``."""
    kind = midline_name(gait, midline)
    if w_t is None:
        return eel_reference_3d.b9a(B9_NAMES[kind]) if gait == "carling" else eel_reference_3d.b9b()
    import dataclasses

    profile = dataclasses.replace(eel_reference_3d.PROFILE, w_t=float(w_t))
    if gait == "carling":
        if kind == "graph":
            def kappa(s, t):
                y1, y2 = eel_reference_3d.carling_slopes(s, t, "cosine")
                return y2 / (1.0 + y1 * y1) ** 1.5

            angle = swimmer3d.curvature_angle(kappa)
        elif kind == "arcsin":
            def angle(s, t):
                return jnp.arcsin(eel_reference_3d.carling_slopes(s, t, "cosine")[0])
        else:
            def angle(s, t):
                return jnp.arctan(eel_reference_3d.carling_slopes(s, t, "cosine")[0])
        return swimmer3d.Swimmer3D(profile, angle, eel_reference_3d.NODES, PERIOD, eel_reference_3d.RAMPS["cosine"][1] * PERIOD, "full")
    c = [float(v) for v in eel_reference_3d.kern_cubic(eel_reference_3d.FAST["K"])]
    period, tail = float(eel_reference_3d.FAST["period"]), float(eel_reference_3d.FAST["tau_tail"])
    fun, end = eel_reference_3d.RAMPS["cosine"]

    def kappa(s, t):
        amp = ((c[3] * s + c[2]) * s + c[1]) * s + c[0]
        return fun(t / period) * amp * jnp.sin(2.0 * jnp.pi * (t / period - tail * s / LENGTH))

    return swimmer3d.Swimmer3D(profile, swimmer3d.curvature_angle(kappa), eel_reference_3d.NODES, period, end * period, "full")


def setup(gait: str, res: int, box=(4.0, 2.0, 1.0), cfl: float = 0.25, w_t: float | None = None,
          eps_cells: float = 1.0, midline: str | None = None) -> dict:
    h = LENGTH / res
    grid = Grid(tuple(int(round(b * res)) for b in box), h)
    sw = swimmer(gait, w_t, midline)
    measure = swimmer3d.make_measure(grid, sw, eps=eps_cells * h)
    m = eel_reference_3d.steps_per_period(h, cfl)
    return {"gait": gait, "res": res, "h": h, "grid": grid, "sw": sw, "measure": measure, "box": tuple(box),
            "steps_per_period": m, "dt": PERIOD / m, "eps_cells": eps_cells}


def _np_state(u, phi):
    return tuple(np.asarray(c) for c in u), np.asarray(phi)


def _rel_fields(a, b) -> float:
    scale = max(float(np.max(np.abs(c))) for c in b)
    diff = max(float(np.max(np.abs(x - y))) for x, y in zip(a, b))
    return diff / scale if scale > 0.0 else diff


def _rel_field(a, b) -> float:
    scale = float(np.max(np.abs(b)))
    diff = float(np.max(np.abs(a - b)))
    return diff / scale if scale > 0.0 else diff


# The lock-step rule of the uploaded-geometry fp64 track. The
# reference's geometry is not continuous in the state: when the body states of reference and device differ by
# one unit in the last place, a single face can change its normal by about 1e-5 (the nearest-section search
# stops after a fixed number of golden-section steps, and which of two equally near sections it ends on is
# decided by round-off). Such a step is a "flip"; the tracks then differ by about 1e-8 and no longer by round-off.
RULE = {"round_off": 1e-10,   # the tolerance on the velocity difference (relative) while the tracks agree
        "flip": 1e-10,        # a flip: the largest mu1n difference of the geometry at the two states exceeds this
        "quiet": 1e-12,       # below this the two geometries count as the same
        "min_steps": 4,       # steps there must be before the first flip, or the case says nothing
        "jump": 3.0,          # growth of the difference over one step that needs a flip to explain it
        "bound": 1e-5}        # the difference may never exceed this


def flip_rule(u, mu) -> dict:
    """The lock-step rule on the per-step velocity difference ``u`` of the uploaded-geometry fp64 track and the
    per-step largest ``mu1n`` difference ``mu`` of the reference's geometry at the reference's and the device's
    stage states (0 where the states are the same bits; all zeros for a case without a free body).

    * ``round_off_until_first_flip``: every step before the first flip (all steps if there is none) has
      ``u < 1e-10``; ``enough_steps_before_first_flip``: there are at least 4 of them (fewer: inconclusive);
    * ``no_jump_without_geometry_difference``: a step whose geometries agree (``mu < 1e-12``) does not raise
      ``u`` by 1e-10 or more over the step before;
    * ``jumps_are_flip_steps``: every step in which ``u`` first reaches 1e-10, or reaches 1e-10 and grows by
      more than a factor 3 over the step before, is a flip step (below 1e-10 the difference is round-off, which
      changes by factors of ten from step to step without any flip);
    * ``below_bound``: ``u < 1e-5`` in every step."""
    r, n = RULE, len(u)
    prev = [0.0] + [float(v) for v in u[:-1]]
    flips = [k for k in range(n) if mu[k] > r["flip"]]
    first = flips[0] if flips else n
    quiet_jumps = [k for k in range(n) if mu[k] < r["quiet"] and not u[k] < prev[k] + r["round_off"]]
    jumps = [k for k in range(n) if u[k] >= r["round_off"]
             and (max(u[:k], default=0.0) < r["round_off"] or u[k] > r["jump"] * prev[k])]
    unexplained = [k for k in jumps if k not in flips]
    return {"steps": n, "steps_before_first_flip": first, "first_flip_step": first + 1 if flips else None,
            "flip_steps": [k + 1 for k in flips], "jump_steps": [k + 1 for k in jumps],
            "jump_steps_without_flip": [k + 1 for k in unexplained],
            "quiet_steps_with_jump": [k + 1 for k in quiet_jumps],
            "u_max_before_first_flip": max(u[:first], default=0.0), "u_max": max(u, default=0.0),
            "round_off_until_first_flip": bool(all(v < r["round_off"] for v in u[:first])),
            "enough_steps_before_first_flip": bool(first >= r["min_steps"]),
            "no_jump_without_geometry_difference": not quiet_jumps,
            "jumps_are_flip_steps": not unexplained,
            "below_bound": bool(max(u, default=0.0) < r["bound"])}


def _case_rule(case: dict) -> dict:
    """:func:`flip_rule` of a lock-step case (its uploaded-geometry fp64 track), with the flips listed."""
    tr = next(t for t in case["tracks"] if t["name"] == "uploaded_f64")
    u = tr["per_step"]["u"]
    record = case.get("stage_record")
    mu = record["mu1n_largest"] if record else [0.0] * len(u)
    rule = flip_rule(u, mu)
    first = rule["steps_before_first_flip"]
    rule["cg_equal_until_first_flip"] = bool(all(a == b for a, b in zip(tr["per_step"]["cg"][:first],
                                                                           case["reference"]["cg"][:first])))
    rule["stage_states_recorded"] = True if record is None else bool(record["complete"])
    flips = []
    for k in rule["flip_steps"]:
        row = record["rows"][k - 1]
        st = max((x for x in row["stages"] if "geometry" in x), key=lambda x: x["geometry"]["largest"]["mu1n"])
        face = st["geometry"]["faces"][0] if st["geometry"]["faces"] else None
        flips.append({"step": k, "stage": st["stage"], "ulps": st["ulps"], "mu1n_diff": st["geometry"]["largest"]["mu1n"],
                      "normal_diff": st["geometry"]["largest"]["normal"], "face": face, "u_after": u[k - 1]})
    rule["flips"] = flips
    return rule


def _lock_checks(cases) -> dict:
    """The checks of lock-step cases. The uploaded-geometry fp64 track follows :func:`flip_rule` (the names say
    what is asked: round-off until the first geometry flip, and no difference that a flip does not explain);
    every case gets its ``rule`` with the flips listed."""
    for c in cases:
        c["rule"] = _case_rule(c)
    rules = [c["rule"] for c in cases]
    tracks = [(c, tr) for c in cases for tr in c["tracks"]]
    return {
        "uploaded_f64_round_off_until_first_flip": all(r["round_off_until_first_flip"] for r in rules),
        "at_least_4_steps_before_first_flip": all(r["enough_steps_before_first_flip"] for r in rules),
        "no_jump_without_geometry_difference": all(r["no_jump_without_geometry_difference"] for r in rules),
        "jumps_explained_by_geometry_flips": all(r["jumps_are_flip_steps"] for r in rules),
        "uploaded_f64_u_below_1e-5": all(r["below_bound"] for r in rules),
        "stage_states_recorded": all(r["stage_states_recorded"] for r in rules),
        "uploaded_f64_cg_equal_until_first_flip": all(r["cg_equal_until_first_flip"] for r in rules),
        "repeat_bitwise": all(all(c["bitwise"].values()) for c in cases),
        "device_f64_u_below_1e-6": all(tr["u_max"] < 1e-6 for _, tr in tracks if tr["name"] == "device_f64"),
        "residual_below_tol": all(tr["residual_max"] <= c["tol"] for c, tr in tracks
                                  if c.get("influence", "full") == "full"),
    }


VARIANTS = {  # name: (dofs, influence, tol)
    "c4_full_1e-10": (4, "full", 1e-10),
    "c4_reuse_1e-10": (4, "reuse", 1e-10),
    "c4_reuse_1e-6": (4, "reuse", 1e-6),
    "c6_full_1e-10": (6, "full", 1e-10),
}


def _scheme_suffix(convection) -> str:
    name = ops.convection_name(convection)
    return "" if name == "central" else f"_conv_{name}"


def _parse_run(text: str) -> dict:
    """``gait:res:box:t_end[:cycle[:influence[:tol]]][/key=value ...]``, the box as ``4x2x1``.

    Options after ``/``: the following window ``ax``, ``wx`` (offset of the seam from the body centre
    and the zone's width along x; negative ``ax`` is ahead of a swimmer heading towards -x), ``ay``,
    ``wy``, ``tau`` (0: reset); diagnostics ``nu`` (viscosity), ``wt`` (tail half width), ``eps``
    (kernel half width in cells), ``conv`` (a convection scheme; without it the default scheme; the
    names of ``ops.CONVECTION`` that the device lacks serve the reference layer only: K4X), ``mid`` (the midline construction of carling: ``arcsin``, ``atan``; :func:`swimmer`).
    """
    head, *opts = text.split("/")
    parts = head.split(":")
    out = {"gait": parts[0], "res": int(parts[1]), "box": tuple(float(v) for v in parts[2].split("x")),
           "t_end": float(parts[3]), "cycle": "float32", "influence": "reuse", "tol": 1e-6, "spec": text}
    if len(parts) > 4:
        out["cycle"] = parts[4]
    if len(parts) > 5:
        out["influence"] = parts[5]
    if len(parts) > 6:
        out["tol"] = float(parts[6])
    kv = dict(o.split("=") for o in opts)
    out["conv"] = ops.convection_name(kv.pop("conv", None))
    mid = kv.pop("mid", None)
    kv = {k: float(v) for k, v in kv.items()}
    out["options"] = kv
    out["fringe"] = None
    if "ax" in kv or "ay" in kv:
        out["fringe"] = fringe.Fringe(ahead=(kv.get("ax"), kv.get("ay"), None),
                                      width=(kv.get("wx", 0.5), kv.get("wy", 0.5), None), tau=kv.get("tau", 0.1))
    out["extra"] = {"fringe": out["fringe"], "nu": kv.get("nu"), "w_t": kv.get("wt"), "eps_cells": kv.get("eps", 1.0),
                    "midline": mid}
    return out


def run_name(r: dict) -> str:
    """The file name of a run (checkpoint folder, snapshot): its spec without the ``/mid=`` option, made a file
    name, with ``_mid_<name>`` appended unless the midline is carling's graph curvature or kern_fast's own. The runs made
    before the option existed are graph-curvature runs and keep their names; a spec that names no midline gets
    the suffix of the default, so that it can never pick up a checkpoint of another construction. The scheme
    follows the same rule: ``_conv_<name>`` after the spec unless the scheme is ``central``, the scheme of the
    runs made when it was the default, whether the spec names the scheme or takes the default."""
    spec = "/".join(part for part in r["spec"].split("/") if not part.startswith(("mid=", "conv=")))
    name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in spec) + _scheme_suffix(r["conv"])
    kind = midline_name(r["gait"], r["extra"]["midline"])
    return name if kind in (None, "graph") else f"{name}_mid_{kind}"


def _run_list(name: str, default: str, quick_default: str, quick: bool) -> list:
    return [_parse_run(v) for v in os.environ.get(name, quick_default if quick else default).split()]


# a zone inside the near field of the body, so that the damping acts on a flow that is not at rest
NEAR_FRINGE = fringe.Fringe(ahead=(-0.75, 0.6, None), width=(0.6, 0.5, None), tau=0.05)


STARTS = [  # (gait, t0, centre in units of the box, yaw)
    ("carling", 0.0, (0.5, 0.5, 0.5), 0.0),
    ("kern_fast", 1.25, (0.0525, 0.465, 0.47), 0.3),
]


def flow_2d(grid: Grid, amp: float = 0.3):
    """A solenoidal periodic velocity field with both signs of every component and a short wave in it:
    ``u = d_y psi``, ``v = -d_x psi`` by differences of a stream function at the cell corners (the
    discrete divergence is zero to rounding). For lock-step tests of the convection schemes."""
    h = grid.h
    lx, ly = grid.lengths
    x = (np.arange(grid.shape[0]) * h)[:, None]
    y = (np.arange(grid.shape[1]) * h)[None, :]
    k = 2.0 * np.pi
    psi = (amp * ly / k * np.cos(2.0 * k * x / lx) * np.cos(k * y / ly)
           + 0.3 * amp * ly / (5.0 * k) * np.sin(7.0 * k * x / lx) * np.sin(5.0 * k * y / ly))
    return (np.roll(psi, -1, axis=1) - psi) / h, -(np.roll(psi, -1, axis=0) - psi) / h


def flow_3d(grid: Grid, amp: float = 0.3):
    """The 3D counterpart of :func:`flow_2d` (reference layout): two stream functions, ``psi`` for (u_x, u_y)
    and ``chi`` for (u_y, u_z)."""
    h = grid.h
    lx, ly, lz = grid.lengths
    nx, ny, nz = grid.shape
    k = 2.0 * np.pi
    x = (np.arange(nx) * h)[:, None, None]
    y = (np.arange(ny) * h)[None, :, None]
    z = (np.arange(nz) * h)[None, None, :]
    zc, xc = z + 0.5 * h, x + 0.5 * h
    psi = (amp * ly / k * np.cos(2.0 * k * x / lx) * np.cos(k * y / ly) * (1.0 + 0.3 * np.cos(k * zc / lz))
           + 0.3 * amp * ly / (3.0 * k) * np.sin(5.0 * k * x / lx) * np.sin(3.0 * k * y / ly) * np.ones_like(zc))
    chi = 0.5 * amp * lz / k * np.cos(2.0 * k * y / ly) * np.cos(k * z / lz) * (1.0 + 0.3 * np.sin(k * xc / lx))
    ux = (np.roll(psi, -1, axis=1) - psi) / h
    uy = -(np.roll(psi, -1, axis=0) - psi) / h + (np.roll(chi, -1, axis=2) - chi) / h
    uz = -(np.roll(chi, -1, axis=1) - chi) / h
    return ux, uy, uz
