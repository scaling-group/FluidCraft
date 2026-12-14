"""LV2: blood flow in a real-shaped left ventricle with the wall motion of a healthy volunteer's cine MRI (heart case
stage 2, step S1).

Data: the MRI set of Obermeier et al. (figshare 10.6084/m9.figshare.24615102, CC BY 4.0; the paper is GAMM-Mitteilungen
47 (2024) e202370004): 25 closed LV surfaces over one cycle (``time-resolved/t1.stl`` ...), the end-diastolic valve parts
(``end-diastolic/``) and the 4D-flow valve velocities (``valve-velocities/velocities.csv``). The data stay outside the
repository; the folder is given on the command line (``--data``).

Geometry:

* Coordinates: the origin at the centre of the mitral annulus, axis 0 the bisector of the two valve normals (pointing
  away from the apex), axis 1 towards the aortic annulus, lengths in D = the mitral annulus diameter. The velocity unit U
  is the peak E-wave mean velocity in the mitral pipe (of diameter D), so the E peak of dV/dt is pi / 4 D^2 U.
* The frames are equally spaced over the period (0.81 s). Each frame's signed distance is computed
  exactly (all triangles, brute force on the GPU; the sign from the winding number) on a background grid of spacing
  h / 2 that covers all frames with a margin; the per-point values over the 25 frames are reduced to a periodic Fourier
  series of ``MODES`` modes. At any time the background distance phi and its time derivative are sums of
  the coefficients; the flow grid's points read them by trilinear interpolation, the normal is the interpolated
  central-difference gradient of phi, and the wall moves with the normal velocity -phi_t / |grad phi| (there is no point
  correspondence between the frames).
* Each valve: an oblique pipe of the annulus radius along the valve normal, a sphere at its end (the knee), a straight
  pipe along axis 0 to the top side; a static ring plate in the valve plane whose opening has the measured orifice area;
  an iris at the top side that opens and closes with the cycle (as revision 2 of stage 1: an opening
  iris has a hole of FIRST_HOLE at once).
* The valve schedule follows the smoothed volume curve: around the end of diastole (its maximum) the aortic iris opens
  over [t_c - RAMP, t_c] and the mitral iris closes over [t_c - RAMP/2, t_c + RAMP/2]; around the end of systole (its
  minimum) the mitral iris opens over [t_s - RAMP, t_s] and the aortic iris closes over [t_s - RAMP/2, t_s + RAMP/2].

The step is the stage-1 one (:mod:`fluidcraft.ref.prescribed_deforming`, ``outflow="balance"``) and the device is
:class:`fluidcraft.cuda.deform3d.Deform3D`, whose per-step geometry here comes from a function that takes the Fourier
tables as arguments (:class:`LV2Deform`), so that the tables are not compiled into the program as constants.

Cases (``python -m fluidcraft.cases.bodies.left_heart_3d <case> --data <MRI folder> --out <path>``):

* ``geometry`` (with ``--step 2``): the geometry checks of the step-2 case (the reference layer, no flow).
* ``run``: the flow on a level for a number of cycles (S1-A, S1-G4, S1-P, S1-R are read from its output).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref import prescribed_deforming as dfm
from fluidcraft.ref.grid import Grid


# ------------------------------------------------------------------ decisions and constants

PERIOD_S = 0.81          # The paper's period; the frames are equally spaced over it
MODES = 10               # Fourier modes kept in time
RE = 2000.0              # Re = U D / nu, U the peak E-wave mean velocity in the mitral pipe (--re sets another;
NU = 1.0 / RE            # S2-C: the blood's own nu = 0.0035 / 1055 m^2/s
EPS_CELLS = 1.0
CONVECTION = "quick"
TOL = 1e-10  # the verification tolerance; runs take a CG mode (CG_DEFAULT)
MAXITER = 500
# The CG tolerance mode of the device solver: production runs use "compute" (1e-6, layer-2 acceptance within
# 10 tol); "verify" is 1e-10, within 100 tol. --cg overrides it; every output records the mode, tol and acceptance.
CG_DEFAULT = "compute"
# The device's stagnation guard for a run: CG_STAG, the window (iterations without a new smallest
# residual before a solve is stopped; None: the device's own 20; --cg-stag), and CG_ACCEPT, the layer-2 acceptance
# factor (the best iterate is kept when its residual is within this many tolerances; None: the mode's; --cg-accept).
# On G2 the residual floor of the weakly linked cells reached 1.07e-5 once, in the nearly
# still flow just after the end of systole; a window of 120 did not lower it.
CG_STAG = None
CG_ACCEPT = None
RAMP = 0.03              # valve ramps, units of T (stage 1, iris2)
OBLIQUE = 0.5            # D: oblique pipe length (>= both radii, so the knee sphere stays inside the oblique pipe)
STRAIGHT = 1.5           # D: straight pipe from the higher knee to the top side
MARGIN = 0.12            # D: LV frames and pipes to the box's side and bottom walls
BG_MARGIN = 0.12         # D: the background grid around the frames' bounding box
PIPE_START = 0.1         # D: the oblique pipes start this far below the annulus plane (into the LV), deeper than the
                         # saddle of the annulus (planarity of the end-diastolic ring)
PLATE_THICK = 2.0        # cells: ring plate thickness
PLUG_MARGIN = 0.06       # D: plates and irises reach this far into the pipe wall
IRIS_THICK = 0.15        # D: iris half depth about the top side (stage 1)
IRIS_OVER = 0.1          # D: a closed iris has inner radius -IRIS_OVER
FIRST_HOLE = 0.1         # D: an opening iris has a hole of this radius at once (stage 1, revision 2)
COURANT = 0.3
PROBE_RADIUS_MM = 10.0   # the valve-velocity disk (Obermeier et al. 2024, section 2.3.2)
PROBE_DIST_MM = 10.0     # its distance downstream of the valve plane (not given in the paper; an assumption)
START_AFTER_ES = 0.02    # units of T: a run starts from rest this long after the end of systole (both ramps done)

LEVELS = {"dev": 12, "G1": 50, "G2": 75}     # D / h (G1 h = 0.85 mm, G2 0.57 mm)
GHOST = (2, 1, 1)

# ------------------------------------------------------------------ step S2
# STEP 1: the S1 case (the LV and two pipes to the top side). STEP 2: S2-A, the LV with the volunteer's left atrium and
# ascending aorta (static, end-diastolic, their openings capped), the four pulmonary veins and the aorta's distal end
# each joined by an oblique pipe, a knee and a straight pipe along +-axis 2 to an open side (both axis-2 sides are
# outflows with backflow, all others walls), the valves as walls about the data's valve surfaces (see
# below), and the LV wall from the volume-constrained interpolation (the frames' Fourier distance shifted by delta(t)
# so that it encloses the Fourier volume curve V_K(t); the S1-G4 fix). Set with --step on the command line.
STEP = 1
OUTLET_IN = 0.1          # D: an outlet pipe starts this far inside its vessel
OUTLET_OBLIQUE = 0.4     # D: oblique outlet pipe length along the opening's normal (>= every outlet radius)
OUTLET_PAST = 1.0        # D: the straight outlet pipe runs this far past its side
SHIFT_SAMPLES = 100      # phases at which delta(t) is solved for before its Fourier series
SHIFT_ITERS = 6          # Newton steps per phase
# Changes after a geometry run missed the criteria S2-G2 and S2-G5:
# * delta(t) keeps SHIFT_MODES modes of its own: its content sits in modes 9 to 12 (the ringing of the frames' truncated
#   series), so the frames' 10 modes lost 43 % of it.
# * The frames' series keeps every mode 25 frames give (S2_MODES) and a time filter weights them (TIME_FILTER):
#   ("truncate", K) keeps modes <= K with weight 1 (K = 10 is MODES); ("spline", lam) is the periodic smoothing
#   spline, mode k weighted 1 / (1 + lam (2 pi k)^4). Set with --filter. The default
#   is the spline with lam = 2.0e-7.
# * The annulus bridges (round cylinders) are replaced by skirts: each vessel's annulus loop is extruded SKIRT into the
#   LV along the valve axis before it is capped, so the join has the annulus' own outline.
# * The valves are walls that are put up and taken down: closed, a shell of half thickness
#   VALVE_HALF_CELLS about the data's valve surface (inner + outer, which follows the saddle of the annulus), extended
#   VALVE_MARGIN beyond the annulus loop along the surface; open, nothing. Over a ramp the half thickness runs from
#   -eps (no trace in the BDIM kernel) to the full value. The wall's material does not move. With each valve the
#   outlets of its side shut too, by lids at the open sides (LID_HALF_CELLS).
# * The mitral orifice while open (MITRAL_OPEN, --mitral): "funnel", the data's open leaflets as a shell (S2-B),
#   PLATE_HALF_CELLS thick, up while the valve is open.
SHIFT_MODES = 30
S2_MODES = 12
TIME_FILTER = ("spline", 2.0e-7)
SKIRT = 0.1              # D
MIN_WALL = 0.06          # D (2.6 mm, 3 cells on G1): the least wall between the left atrium and the aorta. The data's
                         # two lumens come as close as 1.6 mm (the aorto-mitral curtain), less than the two cells a
                         # wall needs to be closed in the BDIM kernel; where the wall is thinner each lumen's surface
                         # is moved back by half the shortfall (at most about 0.5 mm, below the MRI's voxel; small changes
                         # of the distance function that close the model are in order)
VALVE_HALF_CELLS = 0.9   # cells: a closed valve's wall is 1.8 h thick, just short of the 2 h at which the BDIM kernel
                         # leaves a face of zero weight in it: the wall blocks the flow across it
                         # (the mixing damps the velocity in it every step) but the chamber behind it stays in the
                         # same live region. A sealed wall made that chamber a live region of its own with an open
                         # side, to which the balance correction gave a share it cannot take, and one sealed at both ends
                         # would be a second null vector of
                         # the coarsest solve.
LID_HALF_CELLS = 2.25    # cells: the lid of an outlet pipe at its open side while its valve is closed (the pulmonary
                         # veins with the mitral valve, the aorta's end with the aortic valve): a slab about the side,
                         # sealed (mu0 = 0 on the outflow faces: no share of the balance, no flux). The closed chamber
                         # then has walls at rest all round, so the net flux through its valve wall is zero. Not a
                         # multiple of half a cell: the lid's face is parallel to the grid, and with 2.5 the faces one
                         # cell inside it sat exactly on the kernel's edge (weights of +-1e-17 instead of 0).
VALVE_MARGIN = 0.03      # D (1.3 mm): the wall reaches this far past the annulus loop (the frames' and the vessels'
                         # rings differ by up to 1.25 mm
PLATE_HALF_CELLS = 1.0   # cells: the half thickness of the open leaflets' shell
MITRAL_OPEN = "funnel"

# ------------------------------------------------------------------ meshes (numpy; the data are read, never trusted)


def read_stl(path: str) -> np.ndarray:
    """Triangles ``(n, 3, 3)`` (float64) of a binary or ASCII STL file."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(np.float64)
    vals = [line.split()[1:4] for line in data.decode("ascii", errors="replace").splitlines()
            if line.strip().startswith("vertex")]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 3, 3)


def write_stl(path: str, verts: np.ndarray, faces: np.ndarray) -> None:
    """A binary STL (for tests)."""
    tri = np.asarray(verts, dtype=np.float32)[np.asarray(faces)]
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tri
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tri)) + rec.tobytes())


def weld(tri: np.ndarray, tol_rel: float = 1e-7):
    """Vertices and faces of a triangle soup, coincident corners merged; degenerate faces dropped."""
    pts = tri.reshape(-1, 3)
    scale = float(np.abs(pts).max()) or 1.0
    q = np.round(pts / (scale * tol_rel)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    verts = pts[first]
    faces = inv.reshape(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[good]


def signed_volume(verts, faces) -> float:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def triangle_area(verts, faces) -> float:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def _edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return e


def boundary_loops(faces) -> list:
    """Vertex indices of each loop of boundary edges (edges used by one face)."""
    e = np.sort(_edges(faces), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    adj: dict = {}
    for a, b in uniq[cnt == 1]:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    seen, loops = set(), []
    for s in adj:
        if s in seen:
            continue
        comp, stack = [], [s]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(adj[x])
        loops.append(np.asarray(comp))
    return loops


def mesh_checks(verts, faces) -> dict:
    """Criterion S1-G1: closed (no boundary edge), manifold (no edge on more than two faces), consistently oriented
    (every interior edge once in each direction), one connected component, positive signed volume (outward)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = _edges(faces)
    es = np.sort(e, axis=1)
    _, cnt = np.unique(es, axis=0, return_counts=True)
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    n = len(verts)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    ncomp, labels = connected_components(g, directed=False)
    used = np.unique(faces)
    ncomp_used = len(np.unique(labels[used]))
    vol = signed_volume(verts, faces)
    out = {"triangles": int(len(faces)), "vertices": int(len(used)), "boundary_edges": int(np.sum(cnt == 1)),
           "nonmanifold_edges": int(np.sum(cnt > 2)), "repeated_directed_edges": int(np.sum(dcnt > 1)),
           "components": int(ncomp_used), "volume": vol}
    out["ok"] = bool(out["boundary_edges"] == 0 and out["nonmanifold_edges"] == 0
                     and out["repeated_directed_edges"] == 0 and out["components"] == 1 and vol > 0.0)
    return out


def plane_fit(p):
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c)
    return c, vt[2]


# ------------------------------------------------------------------ Fourier series in the phase (period 1)


def fourier_coefficients(values, modes: int):
    """Coefficients ``(2 modes + 1, ...)`` of samples ``values[j]`` at phases j / N (N = len(values)):
    ``[c0, a_1 .. a_K, b_1 .. b_K]`` with f = c0 + sum a_k cos(2 pi k x) + b_k sin(2 pi k x)."""
    v = np.asarray(values, dtype=np.float64)
    n = v.shape[0]
    if 2 * modes >= n:
        raise ValueError(f"{modes} modes need more than {2 * modes} samples, got {n}")
    x = np.arange(n) / n
    rows = [np.full(n, 1.0 / n)]
    rows += [2.0 / n * np.cos(2 * np.pi * k * x) for k in range(1, modes + 1)]
    rows += [2.0 / n * np.sin(2 * np.pi * k * x) for k in range(1, modes + 1)]
    return np.tensordot(np.stack(rows), v, axes=1)


def basis(x, modes: int, xp=jnp):
    k = xp.arange(1, modes + 1, dtype=xp.float64)
    w = 2.0 * np.pi * k * x
    return xp.concatenate([xp.ones(1, dtype=xp.float64), xp.cos(w), xp.sin(w)])


def dbasis(x, modes: int, xp=jnp):
    """d/dx of :func:`basis`."""
    k = xp.arange(1, modes + 1, dtype=xp.float64)
    w = 2.0 * np.pi * k * x
    return xp.concatenate([xp.zeros(1, dtype=xp.float64), -2.0 * np.pi * k * xp.sin(w), 2.0 * np.pi * k * xp.cos(w)])


def time_weights(modes: int) -> np.ndarray:
    """The weights of TIME_FILTER on the coefficients ``[c0, a_1 .. a_K, b_1 .. b_K]``."""
    kind, par = TIME_FILTER
    k = np.arange(1, modes + 1, dtype=np.float64)
    if kind == "truncate":
        w = (k <= par + 0.5).astype(np.float64)
    elif kind == "spline":
        w = 1.0 / (1.0 + par * (2.0 * np.pi * k) ** 4)
    else:
        raise ValueError(f"unknown time filter {kind!r}")
    return np.concatenate([np.ones(1), w, w])


# ------------------------------------------------------------------ the case: data, frame, units


def _sha(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def load_case(data: str) -> dict:
    """Frames, valve geometry, coordinates and units from the MRI folder of figshare 24615102."""
    modes = S2_MODES if STEP == 2 else MODES
    wt = time_weights(modes) if STEP == 2 else np.ones(2 * modes + 1)
    tp = np.loadtxt(os.path.join(data, "time-resolved", "timepoints.csv"), delimiter=";", skiprows=1,
                    encoding="utf-8-sig", ndmin=2)
    idx = [int(round(k)) for k in tp[:, 0]]
    paths = [os.path.join(data, "time-resolved", f"t{k}.stl") for k in idx]
    raw = [weld(read_stl(p)) for p in paths]
    ed_lv = weld(read_stl(os.path.join(data, "end-diastolic", "left-ventricle.stl")))
    loops = boundary_loops(ed_lv[1])
    fits = []
    for lp in loops:
        c, n = plane_fit(ed_lv[0][lp])
        r = float(np.linalg.norm(ed_lv[0][lp] - c, axis=1).mean())
        fits.append((r, c, n, ed_lv[0][lp]))
    fits.sort(key=lambda f: -f[0])
    if len(fits) < 2:
        raise ValueError("the end-diastolic LV needs two openings (mitral, aortic)")
    (r_m, c_m, n_m, ring_m), (r_a, c_a, n_a, ring_a) = fits[:2]
    saddle = {"mitral": float(np.max(np.abs((ring_m - c_m) @ n_m))),     # m: the ring's largest distance from its plane
              "aortic": float(np.max(np.abs((ring_a - c_a) @ n_a)))}
    v_ed = ed_lv[0]
    apex = v_ed[np.argmax(np.abs((v_ed - c_m) @ n_m))]
    if (apex - c_m) @ n_m > 0:
        n_m = -n_m
    if (apex - c_a) @ n_a > 0:
        n_a = -n_a
    e0 = n_m + n_a
    e0 /= np.linalg.norm(e0)
    w = (c_a - c_m) - ((c_a - c_m) @ e0) * e0
    e1 = w / np.linalg.norm(w)
    e2 = np.cross(e0, e1)
    rot = np.stack([e0, e1, e2])
    dia = 2.0 * r_m

    def local(x):
        return (np.asarray(x) - c_m) @ rot.T / dia

    frames = [(local(v), f) for v, f in raw]
    areas = {}
    for name in ("mitral-valve_inner", "aortic-valve_inner"):
        v, f = weld(read_stl(os.path.join(data, "end-diastolic", name + ".stl")))
        areas[name] = triangle_area(v, f) / dia ** 2
    vols = np.asarray([signed_volume(v, f) for v, f in frames])
    vc = fourier_coefficients(vols, modes) * wt
    x = np.linspace(0.0, 1.0, 20001)[:-1]
    dvdx = np.asarray([dbasis(xx, modes, np) @ vc for xx in x])
    period = float(dvdx.max() / (np.pi / 4.0))                 # T in D / U: the E peak is pi/4 D^2 U
    speed = period * dia / PERIOD_S                             # U in m/s
    vx = np.asarray([basis(xx, modes, np) @ vc for xx in x])
    case = {
        "data": os.path.abspath(data), "sha": _sha(paths), "frame_files": [os.path.basename(p) for p in paths],
        "frame_times_listed": tp[:, 1].tolist(), "frames": frames, "modes": modes,
        "D_m": dia, "U_mps": speed, "T": period, "rot": rot, "c_mitral_m": c_m,
        "mitral": {"c": np.zeros(3), "n": rot @ n_m, "R": 0.5, "open_area": areas["mitral-valve_inner"]},
        "aortic": {"c": local(c_a), "n": rot @ n_a, "R": r_a / dia, "open_area": areas["aortic-valve_inner"]},
        "volumes": vols, "vol_coef": vc, "saddle_D": {k: v / dia for k, v in saddle.items()},
        "ed_phase": float(x[np.argmax(vx)]), "es_phase": float(x[np.argmin(vx)]),
        "q_max": float(dvdx.max() / period), "q_min": float(dvdx.min() / period),
    }
    case["q_ref"] = max(abs(case["q_max"]), abs(case["q_min"]))
    case["schedule"] = schedule(case["ed_phase"], case["es_phase"])
    case["wt"] = wt
    if STEP == 2:
        case["filter"] = [TIME_FILTER[0], float(TIME_FILTER[1])]
        case["vessels"] = load_vessels(data, local, dia, case)
        case["valves"] = load_valves(data, local, dia, case)
    return case


def directed_loops(faces) -> list:
    """Each loop of boundary edges as an ordered vertex cycle, in the direction the edges have in their faces."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    es = np.sort(e, axis=1)
    _, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
    nxt = {int(a): int(b) for (a, b), c in zip(e, cnt[inv.ravel()]) if c == 1}
    seen, loops = set(), []
    for s in nxt:
        if s in seen:
            continue
        cyc, x = [], s
        while x not in seen:
            seen.add(x)
            cyc.append(x)
            x = nxt[x]
        loops.append(np.asarray(cyc))
    return loops


def cap_openings(verts, faces):
    """Close every opening of an oriented open mesh with a fan to the loop's centroid, oriented like the mesh (each
    boundary edge a -> b gets the cap face b, a, centroid). Returns the closed mesh and per opening its centroid, the
    outward unit normal (area-weighted over the cap) and the mean radius."""
    v = [np.asarray(verts, float)]
    f = [np.asarray(faces)]
    n0 = len(verts)
    openings = []
    for k, lp in enumerate(directed_loops(faces)):
        c = verts[lp].mean(axis=0)
        ic = n0 + k
        v.append(c[None])
        cap = np.stack([np.roll(lp, -1), lp, np.full(len(lp), ic)], axis=1)
        f.append(cap)
        a, b = verts[cap[:, 0]], verts[cap[:, 1]]
        nrm = np.cross(a - c, b - c).sum(axis=0)
        openings.append({"c": c, "n": nrm / np.linalg.norm(nrm), "r": float(np.linalg.norm(verts[lp] - c,
                                                                                            axis=1).mean()),
                         "points": int(len(lp))})
    return np.concatenate(v), np.concatenate(f), openings


def extrude_loop(verts, faces, loop, offset):
    """An open oriented mesh with the boundary loop ``loop`` (an ordered vertex cycle, in the direction its edges have
    in their faces) moved out by ``offset``: a band of faces from the loop to its copy, oriented like the mesh. The
    copy is the new boundary loop, in the same direction."""
    v = np.asarray(verts, float)
    lp = np.asarray(loop)
    idx = len(v) + np.arange(len(lp))
    a, b, a2, b2 = lp, np.roll(lp, -1), idx, np.roll(idx, -1)
    band = np.concatenate([np.stack([b, a, a2], axis=1), np.stack([b, a2, b2], axis=1)])
    return np.concatenate([v, v[lp] + np.asarray(offset)]), np.concatenate([np.asarray(faces), band])


def flange(verts, faces, loop, margin: float):
    """An open surface extended by ``margin`` beyond the boundary loop ``loop`` (an ordered vertex cycle), along the
    surface: every loop vertex moves away from the mean of its neighbours, perpendicular to the loop (the directions
    averaged twice along the loop)."""
    v = np.asarray(verts, float)
    e = np.unique(np.sort(_edges(np.asarray(faces)), axis=1), axis=0)
    nb = np.zeros_like(v)
    cnt = np.zeros(len(v))
    for i, j in ((0, 1), (1, 0)):
        np.add.at(nb, e[:, i], v[e[:, j]])
        np.add.at(cnt, e[:, i], 1.0)
    lp = np.asarray(loop)
    q = v[lp]
    tan = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-300)
    out = q - nb[lp] / cnt[lp, None]
    out -= np.sum(out * tan, axis=1, keepdims=True) * tan
    for _ in range(3):
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)
        out = out + np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)
    idx = len(v) + np.arange(len(lp))
    a, b, a2, b2 = lp, np.roll(lp, -1), idx, np.roll(idx, -1)
    band = np.concatenate([np.stack([b, a, a2], axis=1), np.stack([b, a2, b2], axis=1)])
    return np.concatenate([v, q + margin * out]), np.concatenate([np.asarray(faces), band])


def _axis_radius(x, c, n):
    q = np.asarray(x) - np.asarray(c)
    s = q @ np.asarray(n)
    return np.linalg.norm(q - s[:, None] * np.asarray(n), axis=1)


def load_valves(data: str, local, dia: float, case) -> dict:
    """S2, the data's valve surfaces in local coordinates. Per valve the closed surface (``*_inner`` and
    ``*_outer`` together, the latter extended VALVE_MARGIN beyond the annulus loop), the centre of the orifice (the
    centroid of the inner part's loop); and the open mitral leaflets (``mitral-valve_open``, extended at their annulus
    end). ``checks``: the loops of each part (S2-G1: inner 1, outer 2, open leaflets 2)."""
    out = {"meshes": {}, "checks": {}}
    h = hashlib.sha256()

    def read(stem):
        path = os.path.join(data, "end-diastolic", stem + ".stl")
        with open(path, "rb") as fh:
            h.update(fh.read())
        v, f = weld(read_stl(path))
        return local(v), f

    for name in ("mitral", "aortic"):
        c, n = np.asarray(case[name]["c"]), np.asarray(case[name]["n"])
        vi, fi = read(f"{name}-valve_inner")
        li = directed_loops(fi)
        vo, fo = read(f"{name}-valve_outer")
        lo_ = directed_loops(fo)
        out["checks"][f"{name}-valve_inner"] = {"triangles": int(len(fi)), "loops": len(li), "ok": len(li) == 1}
        out["checks"][f"{name}-valve_outer"] = {"triangles": int(len(fo)), "loops": len(lo_), "ok": len(lo_) == 2}
        k = int(np.argmax([_axis_radius(vo[lp], c, n).mean() for lp in lo_]))
        vo, fo = flange(vo, fo, lo_[k], VALVE_MARGIN)
        out["meshes"][name] = (np.concatenate([vi, vo]), np.concatenate([fi, fo + len(vi)]))
        out[name] = {"orifice_c": vi[li[0]].mean(axis=0), "r_max": float(_axis_radius(vo, c, n).max())}
    c, n = np.asarray(case["mitral"]["c"]), np.asarray(case["mitral"]["n"])
    vf, ff = read("mitral-valve_open")
    lf = directed_loops(ff)
    out["checks"]["mitral-valve_open"] = {"triangles": int(len(ff)), "loops": len(lf), "ok": len(lf) == 2}
    k = int(np.argmax([_axis_radius(vf[lp], c, n).mean() for lp in lf]))
    out["meshes"]["funnel"] = flange(vf, ff, lf[k], VALVE_MARGIN)
    out["sha"] = h.hexdigest()
    return out


def load_vessels(data: str, local, dia: float, case) -> dict:
    """S2: the end-diastolic left atrium and ascending aorta in local coordinates, each opening capped (S2-G1 checks the
    closed meshes); the outlets (every opening except the two annuli) with centre, outward normal and radius (D).
    ``skirts``, per vessel a closed prism from its annulus loop SKIRT into the LV along the valve axis
    (the join with the LV has the annulus' own outline; in place of the round annulus bridges)."""
    out = {"meshes": {}, "outlets": [], "checks": {}, "skirts": {}}
    rings = {"mitral": np.asarray(case["mitral"]["c"]), "aortic": np.asarray(case["aortic"]["c"])}
    for name, ring in (("left-atrium", "mitral"), ("aorta", "aortic")):
        v, f = weld(read_stl(os.path.join(data, "end-diastolic", name + ".stl")))
        v = local(v)
        vc, fc, ops = cap_openings(v, f)
        if signed_volume(vc, fc) < 0.0:          # the data's orientation inward: flip and cap again
            f = f[:, ::-1]
            vc, fc, ops = cap_openings(v, f)
        chk = mesh_checks(vc, fc)
        chk["openings"] = len(ops)
        out["checks"][name] = chk
        out["meshes"][name] = (vc, fc)
        k_ring = int(np.argmin([np.linalg.norm(o["c"] - rings[ring]) for o in ops]))
        chk["annulus_offset_D"] = float(np.linalg.norm(ops[k_ring]["c"] - rings[ring]))
        loops = directed_loops(f)
        k = int(np.argmin([np.linalg.norm(v[lp].mean(axis=0) - rings[ring]) for lp in loops]))
        ring_pts = v[loops[k]]
        m = len(ring_pts)
        band = np.empty((0, 3), dtype=np.int64)
        sv_, sf_ = extrude_loop(ring_pts, band, np.arange(m), -SKIRT * np.asarray(case[ring]["n"]))
        sv_, sf_, _ = cap_openings(sv_, sf_)
        if signed_volume(sv_, sf_) < 0.0:
            sf_ = sf_[:, ::-1]
        out["skirts"][ring] = (sv_, sf_)
        chk["skirt"] = mesh_checks(sv_, sf_)
        for k, o in enumerate(ops):
            if k != k_ring:
                out["outlets"].append({"vessel": name, "c": o["c"], "n": o["n"], "R": o["r"],
                                       "R_mm": o["r"] * dia * 1e3})
    # every vertex of the vessels and their skirts (the layout's boxes are built around them)
    out["points"] = np.concatenate([out["meshes"]["left-atrium"][0], out["meshes"]["aorta"][0]]
                                   + [sk[0] for sk in out["skirts"].values()])
    h = hashlib.sha256()
    for name in ("left-atrium", "aorta"):
        with open(os.path.join(data, "end-diastolic", name + ".stl"), "rb") as fh:
            h.update(fh.read())
    out["sha"] = h.hexdigest()
    return out


def volume(case, t):
    """The smoothed volume (D^3) at time ``t`` (D / U)."""
    return basis(jnp.asarray(t) / case["T"], case["modes"]) @ jnp.asarray(case["vol_coef"])


def flow_rate(case, t):
    """dV/dt of the smoothed volume (D^2 U); filling positive."""
    return dbasis(jnp.asarray(t) / case["T"], case["modes"]) @ jnp.asarray(case["vol_coef"]) / case["T"]


def schedule(ed: float, es: float) -> dict:
    """Ramp starts (phases) of the two irises (module docstring): open, close."""
    return {"mitral": ((es - RAMP) % 1.0, (ed - 0.5 * RAMP) % 1.0),
            "aortic": ((ed - RAMP) % 1.0, (es - 0.5 * RAMP) % 1.0), "ramp": RAMP}


def _ramp(x):
    x = jnp.clip(x, 0.0, 1.0)
    return jnp.sin(0.5 * jnp.pi * x) ** 2


def opening(case, t):
    """``(mitral, aortic)`` opening in [0, 1] at time ``t``."""
    sc = case["schedule"]
    w = sc["ramp"]
    x = jnp.asarray(t) / case["T"]
    out = []
    for name in ("mitral", "aortic"):
        o, c = sc[name]
        p = jnp.mod(x - o, 1.0)
        c_rel = (c - o) % 1.0
        val = jnp.where(p < w, _ramp(p / w), jnp.where(p < c_rel, 1.0, 1.0 - _ramp((p - c_rel) / w)))
        out.append(jnp.where(p >= c_rel + w, 0.0, val))
    return tuple(out)


def in_ramp(case, t) -> bool:
    sc = case["schedule"]
    x = (float(t) / case["T"]) % 1.0
    return any(((x - s) % 1.0) < sc["ramp"] for name in ("mitral", "aortic") for s in sc[name])


# ------------------------------------------------------------------ layout of a level


def _round_up(n: int, m: int) -> int:
    return int(math.ceil(n / m) * m)


def layout(case, level: str) -> dict:
    """Grid, origin (grid coordinates of the local origin), pipes, top side and background grid of ``level``."""
    if STEP == 2:
        return _layout_s2(case, level)
    per_d = LEVELS[level]
    h = 1.0 / per_d
    frames = case["frames"]
    lo = np.min([v.min(axis=0) for v, _ in frames], axis=0)
    hi = np.max([v.max(axis=0) for v, _ in frames], axis=0)
    pipes = {}
    for name in ("mitral", "aortic"):
        vv = case[name]
        n, c, r = vv["n"], vv["c"], vv["R"]
        start = c - PIPE_START * n
        knee = c + OBLIQUE * n
        pipes[name] = {"c": c, "n": n, "R": r, "start": start, "knee": knee,
                       "inner": math.sqrt(vv["open_area"] / math.pi)}
        for p in (start, knee):
            lo = np.minimum(lo, p - r)
            hi = np.maximum(hi, p + r)
    km, ka = pipes["mitral"]["knee"], pipes["aortic"]["knee"]
    gap = float(np.hypot(*(km[1:] - ka[1:]))) - pipes["mitral"]["R"] - pipes["aortic"]["R"]
    if gap < 0.1:
        raise ValueError(f"the straight pipes are {gap:.3f} D apart; lengthen OBLIQUE")
    top = max(km[0], ka[0]) + STRAIGHT
    lo = lo - MARGIN
    hi = hi + MARGIN
    stored = [_round_up(int(math.ceil((top - lo[0]) / h)) + 2 * GHOST[0], 16)]
    for e in (1, 2):
        stored.append(_round_up(int(math.ceil((hi[e] - lo[e]) / h)) + 2 * GHOST[e], 32))
    cells = tuple(s - 2 * g for s, g in zip(stored, GHOST))
    grid = Grid.bounded(cells, h, ghost=GHOST)
    origin = np.array([cells[0] * h - top,
                       0.5 * (cells[1] * h - (hi[1] + lo[1])),
                       0.5 * (cells[2] * h - (hi[2] + lo[2]))])
    hb = 0.5 * h
    blo = np.min([v.min(axis=0) for v, _ in frames], axis=0) - BG_MARGIN
    bhi = np.max([v.max(axis=0) for v, _ in frames], axis=0) + BG_MARGIN
    bn = tuple(int(math.ceil((bhi[e] - blo[e]) / hb)) + 1 for e in range(3))
    return {"level": level, "per_d": per_d, "h": h, "grid": grid, "origin": origin, "top": top, "pipes": pipes,
            "bg_lo": blo, "bg_h": hb, "bg_n": bn, "cells": cells, "stored": tuple(stored)}


def _layout_s2(case, level: str) -> dict:
    """S2: the box around the LV frames, the left atrium, the aorta and the outlet pipes' oblique parts and knees, with
    MARGIN; both axis-2 sides are the open sides the straight outlet pipes run to. The LV's background grid as S1, and
    a second one (same spacing) around the two vessels for their static distance."""
    per_d = LEVELS[level]
    h = 1.0 / per_d
    frames = case["frames"]
    ves = case["vessels"]
    flo = np.min([v.min(axis=0) for v, _ in frames], axis=0)
    fhi = np.max([v.max(axis=0) for v, _ in frames], axis=0)
    vv = ves["points"]
    lo = np.minimum(flo, vv.min(axis=0))
    hi = np.maximum(fhi, vv.max(axis=0))
    outlets = []
    for o in ves["outlets"]:
        n, c, r = np.asarray(o["n"]), np.asarray(o["c"]), o["R"]
        if r > OUTLET_OBLIQUE:
            raise ValueError(f"an outlet of radius {r:.3f} D is wider than OUTLET_OBLIQUE")
        start = c - OUTLET_IN * n
        knee = c + OUTLET_OBLIQUE * n
        side = 1 if n[2] >= 0.0 else -1
        outlets.append({"vessel": o["vessel"], "c": c, "n": n, "R": r, "start": start, "knee": knee, "side": side})
        for p in (start, knee):
            lo = np.minimum(lo, p - r)
            hi = np.maximum(hi, p + r)
    lo = lo - MARGIN
    hi = hi + MARGIN
    stored = [_round_up(int(math.ceil((hi[0] - lo[0]) / h)) + 2 * GHOST[0], 16)]
    for e in (1, 2):
        stored.append(_round_up(int(math.ceil((hi[e] - lo[e]) / h)) + 2 * GHOST[e], 32))
    cells = tuple(s - 2 * g for s, g in zip(stored, GHOST))
    grid = Grid.bounded(cells, h, ghost=GHOST)
    origin = np.array([0.5 * (cells[e] * h - (hi[e] + lo[e])) for e in range(3)])
    side_pos = {1: cells[2] * h - origin[2], -1: -origin[2]}           # local axis-2 positions of the two sides
    for o in outlets:
        o["straight"] = float(abs(side_pos[o["side"]] - o["knee"][2])) + OUTLET_PAST
    pipes = {}
    for name in ("mitral", "aortic"):
        v_ = case[name]
        pipes[name] = {"c": v_["c"], "n": v_["n"], "R": v_["R"], "inner": math.sqrt(v_["open_area"] / math.pi),
                       "orifice_c": case["valves"][name]["orifice_c"]}
    hb = 0.5 * h
    vmargin = max(BG_MARGIN, (VALVE_HALF_CELLS + 3.0) * h)      # the valve tables reach past the walls' kernel
    valves = {}
    for key, (vv_, _) in case["valves"]["meshes"].items():
        wlo, whi = vv_.min(axis=0) - vmargin, vv_.max(axis=0) + vmargin
        valves[key] = {"lo": wlo, "n": tuple(int(math.ceil((whi[e] - wlo[e]) / hb)) + 1 for e in range(3)),
                       "margin": vmargin}
    blo, bhi = flo - BG_MARGIN, fhi + BG_MARGIN
    bn = tuple(int(math.ceil((bhi[e] - blo[e]) / hb)) + 1 for e in range(3))
    vlo, vhi = vv.min(axis=0) - BG_MARGIN, vv.max(axis=0) + BG_MARGIN
    vn = tuple(int(math.ceil((vhi[e] - vlo[e]) / hb)) + 1 for e in range(3))
    return {"level": level, "per_d": per_d, "h": h, "grid": grid, "origin": origin, "top": float(hi[0]),
            "pipes": pipes, "outlets": outlets, "sides": {"low": float(side_pos[-1]), "high": float(side_pos[1])},
            "bg_lo": blo, "bg_h": hb, "bg_n": bn, "vbg_lo": vlo, "vbg_n": vn, "cells": cells, "stored": tuple(stored),
            "step": 2, "valves": valves}


# ------------------------------------------------------------------ exact signed distance of a closed mesh (JAX)


def _pair_terms(p, a, b, c):
    """Squared distance and solid angle of every (point, triangle) pair: p (P, 1, 3), a, b, c (1, T, 3)."""
    def dot(x, y):
        return jnp.sum(x * y, axis=-1)

    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = dot(ab, ab), dot(ab, ac), dot(ac, ac)
    d20, d21 = dot(ap, ab), dot(ap, ac)
    den = d00 * d11 - d01 * d01
    den = jnp.where(den > 0.0, den, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    nrm = jnp.cross(ab, ac)
    nn = dot(nrm, nrm)
    plane = dot(ap, nrm) ** 2 / jnp.where(nn > 0.0, nn, 1.0)

    def seg(q, e0, e1):
        e = e1 - e0
        ee = dot(e, e)
        s = jnp.clip(dot(q - e0, e) / jnp.where(ee > 0.0, ee, 1.0), 0.0, 1.0)
        r = q - e0 - s[..., None] * e
        return dot(r, r)

    edges = jnp.minimum(jnp.minimum(seg(p, a, b), seg(p, b, c)), seg(p, c, a))
    d2 = jnp.where(inside, plane, edges)
    xa, xb, xc = a - p, b - p, c - p
    la, lb, lc = (jnp.sqrt(dot(x, x)) for x in (xa, xb, xc))
    num = dot(xa, jnp.cross(xb, xc))
    dn = la * lb * lc + dot(xa, xb) * lc + dot(xa, xc) * lb + dot(xb, xc) * la
    return d2, 2.0 * jnp.arctan2(num, dn)


def mesh_sdf(verts, faces, points, chunk: int = 2048):
    """Signed distance (positive inside) of ``points`` (P, 3) to the closed, outward-oriented mesh: the minimum over
    every triangle, the sign from the winding number (> 1/2 inside)."""
    tri = jnp.asarray(np.asarray(verts)[np.asarray(faces)])
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    pts = jnp.asarray(points)
    n = pts.shape[0]
    pad = (-n) % chunk
    pts = jnp.concatenate([pts, jnp.zeros((pad, 3), pts.dtype)]) if pad else pts

    def one(q):
        d2, om = _pair_terms(q[:, None, :], a, b, c)
        dist = jnp.sqrt(jnp.min(d2, axis=1))
        wind = jnp.sum(om, axis=1) / (4.0 * jnp.pi)
        return jnp.where(wind > 0.5, dist, -dist)

    out = jax.lax.map(one, pts.reshape(-1, chunk, 3))
    return out.reshape(-1)[:n]


def mesh_udf(verts, faces, points, chunk: int = 2048):
    """Unsigned distance of ``points`` (P, 3) to a triangle mesh (open or closed): the minimum over every triangle."""
    tri = jnp.asarray(np.asarray(verts)[np.asarray(faces)])
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    pts = jnp.asarray(points)
    n = pts.shape[0]
    pad = (-n) % chunk
    pts = jnp.concatenate([pts, jnp.zeros((pad, 3), pts.dtype)]) if pad else pts
    out = jax.lax.map(lambda q: jnp.sqrt(jnp.min(_pair_terms(q[:, None, :], a, b, c)[0], axis=1)),
                      pts.reshape(-1, chunk, 3))
    return out.reshape(-1)[:n]


def renormalised_distance(phi, grad_norm, near, floor: float = 0.5):
    """A distance from a level-set value ``phi`` that is not exactly a distance (an interpolation of distances):
    ``phi / |grad phi|`` (the distance to first order; ``|grad phi|`` floored at ``floor``) within ``near`` of the
    surface, ``phi`` itself beyond ``3 near``, and between the two a C1 blend of the divisor in ``|phi|`` (smoothstep
    over ``2 near``, wide enough that the result stays monotone in ``phi`` for ``|grad phi|`` down to about 0.5), so the
    result is continuous in ``phi``. (Replaces a switch at ``|phi| = near`` that jumped by ``near`` times
    ``1 - 1/|grad phi|``.) Inside ``near`` the value is the same as before the change."""
    a = jnp.abs(phi)
    s = jnp.clip((a - near) / (2.0 * near), 0.0, 1.0)
    w = 1.0 - s * s * (3.0 - 2.0 * s)
    return phi / (w * jnp.maximum(grad_norm, floor) + (1.0 - w))


def heaviside(phi, eps):
    """The smoothed step of the BDIM kernel (1 inside, 0 outside, width 2 eps)."""
    x = jnp.clip(phi / eps, -1.0, 1.0)
    return 0.5 * (1.0 + x + jnp.sin(jnp.pi * x) / jnp.pi)


def _bg_points(lay):
    axes = [lay["bg_lo"][e] + lay["bg_h"] * np.arange(lay["bg_n"][e]) for e in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _lv_tables(case, lay, cache: str | None = None, log=print) -> dict:
    """The Fourier coefficients of the frames' signed distances on the background grid of ``lay``, and per frame the
    volume of its distance (smoothed step, eps = the background spacing) against the mesh volume (S1-G2)."""
    key = hashlib.sha256(json.dumps({"sha": case["sha"], "modes": case["modes"], "lo": lay["bg_lo"].tolist(),
                                     "h": lay["bg_h"], "n": lay["bg_n"], "v": 1}).encode()).hexdigest()[:16]
    path = os.path.join(cache, f"lv2-{lay['level']}-{key}.npz") if cache else None
    if path and os.path.exists(path):
        z = np.load(path)
        log(f"tables from {path}")
        return {"coef": jnp.asarray(z["coef"]), "sdf_volume": z["sdf_volume"].tolist(), "seconds": 0.0,
                "cached": path}
    t0 = time.time()
    pts = jnp.asarray(_bg_points(lay))
    n = len(case["frames"])
    modes = case["modes"]
    coef = jnp.zeros((2 * modes + 1, pts.shape[0]))
    hb = lay["bg_h"]
    sdf_vol = []
    for j, (v, f) in enumerate(case["frames"]):
        phi = mesh_sdf(v, f, pts)
        coef = coef + jnp.asarray(fourier_coefficients(np.eye(n)[j], modes))[:, None] * phi[None, :]
        sdf_vol.append(float(jnp.sum(heaviside(phi, hb)) * hb ** 3))
        log(f"frame {j + 1}/{n}: {time.time() - t0:.1f} s")
    coef = coef.reshape((2 * modes + 1,) + tuple(lay["bg_n"]))
    out = {"coef": coef, "sdf_volume": sdf_vol, "seconds": time.time() - t0}
    if path:
        os.makedirs(cache, exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, coef=np.asarray(coef), sdf_volume=np.asarray(sdf_vol))
        os.replace(tmp, path)
        out["cached"] = path
    return out


def dheaviside(phi, eps):
    """d/dphi of :func:`heaviside`."""
    x = phi / eps
    return jnp.where(jnp.abs(x) < 1.0, 0.5 * (1.0 + jnp.cos(jnp.pi * x)) / eps, 0.0)


def volume_shift(case, coef, hb, samples: int = SHIFT_SAMPLES, iters: int = SHIFT_ITERS) -> dict:
    """The volume-constrained interpolation (S2): at ``samples`` phases j / samples, the shift delta
    such that the smoothed-step volume of phi_K - delta on the background grid equals the Fourier volume curve V_K
    (Newton on V(delta), dV/ddelta = -area), and the Fourier coefficients of delta over the phase (SHIFT_MODES modes,
    fewer when the samples do not carry them). Reports
    max |V(phi_K) - V_K| / SV before and max |V(phi_K - delta_K(x)) - V_K| / SV after, delta_K being the series (S2-G2),
    the latter also at the midpoints between the samples."""
    modes, vc = case["modes"], np.asarray(case["vol_coef"])
    sv = float(np.max(case["volumes"]) - np.min(case["volumes"]))
    cell = hb ** 3

    @jax.jit
    def vol_area(x, d):
        phi = jnp.tensordot(basis(x, modes), coef, axes=1) - d
        return jnp.sum(heaviside(phi, hb)) * cell, jnp.sum(dheaviside(phi, hb)) * cell

    deltas, before = [], []
    for j in range(samples):
        x = j / samples
        vk = float(basis(x, modes, np) @ vc)
        d = 0.0
        for k in range(iters):
            v, a = (float(q) for q in vol_area(x, d))
            if k == 0:
                before.append(abs(v - vk) / sv)
            d = d + (v - vk) / a
        deltas.append(d)
    sm = min(SHIFT_MODES, (samples - 1) // 2)
    dcoef = fourier_coefficients(np.asarray(deltas), sm)
    after = []
    for j in range(2 * samples):
        x = j / (2 * samples)
        v, _ = vol_area(x, float(basis(x, sm, np) @ dcoef))
        after.append(abs(float(v) - float(basis(x, modes, np) @ vc)) / sv)
    return {"dcoef": dcoef, "delta": deltas, "before_max": float(max(before)), "after_max": float(max(after)),
            "delta_max_D": float(np.max(np.abs(deltas))), "shift_modes": sm}


def build_tables(case, lay, cache: str | None = None, log=print) -> dict:
    """The LV's Fourier tables (:func:`_lv_tables`); for S2 also the volume-constrained shift delta(t) (``dcoef``, with
    the S2-G2 numbers) and the static distance table of the left atrium and aorta (``vessel``), each cached."""
    out = _lv_tables(case, lay, cache, log)
    if lay.get("step", 1) != 2:
        return out
    t0 = time.time()
    # the time filter's weights go into the coefficients once; everything after reads the weighted series
    out["coef"] = jnp.asarray(out["coef"]) * jnp.asarray(case["wt"])[:, None, None, None]
    key = hashlib.sha256(json.dumps({"sha": case["sha"], "modes": case["modes"], "lo": lay["bg_lo"].tolist(),
                                     "h": lay["bg_h"], "n": lay["bg_n"], "samples": SHIFT_SAMPLES,
                                     "iters": SHIFT_ITERS, "filter": case["filter"], "shift_modes": SHIFT_MODES,
                                     "v": 2}).encode()).hexdigest()[:16]
    path = os.path.join(cache, f"lv2s2-shift-{lay['level']}-{key}.npz") if cache else None
    if path and os.path.exists(path):
        z = np.load(path)
        sh = {"dcoef": z["dcoef"], "delta": z["delta"].tolist(), "before_max": float(z["before_max"]),
              "after_max": float(z["after_max"]), "delta_max_D": float(z["delta_max_D"]),
              "shift_modes": int(z["shift_modes"])}
        log(f"shift from {path}")
    else:
        sh = volume_shift(case, jnp.asarray(out["coef"]), lay["bg_h"])
        if path:
            tmp = path + ".tmp.npz"
            np.savez(tmp, **{k: np.asarray(v) for k, v in sh.items()})
            os.replace(tmp, path)
        log(f"shift: {time.time() - t0:.1f} s")
    out["dcoef"] = jnp.asarray(sh["dcoef"])
    out["shift"] = {k: v for k, v in sh.items() if k != "dcoef"}
    t1 = time.time()
    ves = case["vessels"]
    key = hashlib.sha256(json.dumps({"sha": ves["sha"], "rot": np.asarray(case["rot"]).tolist(), "D": case["D_m"],
                                     "lo": lay["vbg_lo"].tolist(), "h": lay["bg_h"], "n": lay["vbg_n"],
                                     "skirt": SKIRT, "min_wall": MIN_WALL, "v": 3}).encode()).hexdigest()[:16]
    path = os.path.join(cache, f"lv2s2-vessel-{lay['level']}-{key}.npz") if cache else None
    if path and os.path.exists(path):
        z = np.load(path)
        out["vessel"] = jnp.asarray(z["vessel"])
        out["min_wall"] = json.loads(str(z["min_wall"]))
        log(f"vessel table from {path}")
    else:
        out["vessel"], out["min_wall"] = vessel_table(ves, lay["vbg_lo"], lay["bg_h"], lay["vbg_n"])
        if path:
            tmp = path + ".tmp.npz"
            np.savez(tmp, vessel=np.asarray(out["vessel"]), min_wall=json.dumps(out["min_wall"]))
            os.replace(tmp, path)
        log(f"vessel table: {time.time() - t1:.1f} s")
    t2 = time.time()
    val = case["valves"]
    for name, (v, f) in val["meshes"].items():      # the unsigned distance to each valve surface
        box = lay["valves"][name]
        key = hashlib.sha256(json.dumps({"sha": val["sha"], "rot": np.asarray(case["rot"]).tolist(), "D": case["D_m"],
                                         "lo": box["lo"].tolist(), "h": lay["bg_h"], "n": box["n"],
                                         "margin": VALVE_MARGIN, "name": name, "v": 1}).encode()).hexdigest()[:16]
        path = os.path.join(cache, f"lv2s2-valve-{name}-{lay['level']}-{key}.npz") if cache else None
        if path and os.path.exists(path):
            out["valve_" + name] = jnp.asarray(np.load(path)["table"])
        else:
            out["valve_" + name] = shell_table(v, f, box["lo"], lay["bg_h"], box["n"])
            if path:
                tmp = path + ".tmp.npz"
                np.savez(tmp, table=np.asarray(out["valve_" + name]))
                os.replace(tmp, path)
    log(f"valve tables: {time.time() - t2:.1f} s")
    out["seconds_s2"] = time.time() - t0
    return out


def keep_apart(da, db, wall: float):
    """Two lumens' signed distances (positive inside) with at least ``wall`` between them: where the wall between the
    two is thinner, each surface moves back by half the shortfall (min(d, (d - d_other - wall) / 2)); elsewhere
    nothing changes."""
    return jnp.minimum(da, 0.5 * (da - db - wall)), jnp.minimum(db, 0.5 * (db - da - wall))


def vessel_table(ves, lo, hb, bn, chunk: int = 2048):
    """S2, the static distance table (4, *bn) of the left atrium and the aorta, kept MIN_WALL apart
    (:func:`keep_apart`), together with their annulus skirts; and what the minimum wall changed: the thinnest wall
    found on the grid, the largest move of a surface and the volume taken from each lumen (D^3)."""
    axes = [lo[e] + hb * np.arange(bn[e]) for e in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    da = mesh_sdf(*ves["meshes"]["left-atrium"], pts, chunk)
    db = mesh_sdf(*ves["meshes"]["aorta"], pts, chunk)
    a, b = keep_apart(da, db, MIN_WALL)
    between = (da < 0.0) & (db < 0.0)
    thin = float(jnp.min(jnp.where(between, -da - db, jnp.inf)))
    info = {"min_wall_D": MIN_WALL, "thinnest_on_grid_D": thin, "largest_move_D": max(0.0, 0.5 * (MIN_WALL - thin)),
            "volume_left_atrium_D3": float(jnp.sum((da > 0.0) & (a <= 0.0)) * hb ** 3),
            "volume_aorta_D3": float(jnp.sum((db > 0.0) & (b <= 0.0)) * hb ** 3),
            "volume_left_atrium_total_D3": float(jnp.sum(da > 0.0) * hb ** 3),
            "volume_aorta_total_D3": float(jnp.sum(db > 0.0) * hb ** 3)}
    d = jnp.maximum(a, b)
    for v, f in ves["skirts"].values():
        d = jnp.maximum(d, mesh_sdf(v, f, pts, chunk))
    phi = d.reshape(bn)
    return jnp.stack([phi] + list(jnp.gradient(phi, hb))), info


def shell_table(verts, faces, lo, hb, bn, chunk: int = 2048):
    """The unsigned distance to a surface on a background grid, and its central-difference gradient: (4, *bn)."""
    axes = [lo[e] + hb * np.arange(bn[e]) for e in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    d = mesh_udf(verts, faces, pts, chunk).reshape(bn)
    return jnp.stack([d] + list(jnp.gradient(d, hb)))


TABLE_KEYS = ("coef", "dcoef", "vessel", "valve_mitral", "valve_aortic", "valve_funnel")


def table_args(tab) -> dict:
    """The arrays of a table set that the geometry functions take as arguments."""
    return {k: tab[k] for k in TABLE_KEYS if k in tab}


# ------------------------------------------------------------------ parts (points in grid coordinates)


def _zeros(points):
    z = jnp.zeros_like(points[0])
    return (z, z, z)


def _local(points, origin):
    return tuple(points[e] - origin[e] for e in range(3))


def lv_part(case, lay, tables, raw: bool = False):
    """The LV cavity (fluid inside) from the Fourier tables: distance, normal and the normal wall velocity. With
    ``raw`` the part returns the interpolated series value phi, its time derivative and |grad phi| instead (for
    diagnosis)."""
    coef = tables["coef"]
    dcoef = tables.get("dcoef")
    lo, hb, bn = lay["bg_lo"], lay["bg_h"], lay["bg_n"]
    origin, modes, period = lay["origin"], case["modes"], case["T"]
    near = 3.0 * hb

    def part(points, t):
        x = jnp.asarray(t) / period
        phi = jnp.tensordot(basis(x, modes), coef, axes=1)
        phit = jnp.tensordot(dbasis(x, modes), coef, axes=1) / period
        grads = jnp.gradient(phi, hb)
        y = _local(points, origin)
        f = [(y[e] - lo[e]) / hb for e in range(3)]
        inbox = (f[0] >= 0.0) & (f[0] <= bn[0] - 1) & (f[1] >= 0.0) & (f[1] <= bn[1] - 1) \
            & (f[2] >= 0.0) & (f[2] <= bn[2] - 1)
        i0 = [jnp.clip(jnp.floor(f[e]), 0, bn[e] - 2).astype(jnp.int32) for e in range(3)]
        w = [jnp.clip(f[e] - i0[e], 0.0, 1.0) for e in range(3)]
        field_snapshots = [phi, phit] + list(grads)
        flat = [a.reshape(-1) for a in field_snapshots]
        vals = [0.0] * len(flat)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    wt = (w[0] if di else 1.0 - w[0]) * (w[1] if dj else 1.0 - w[1]) * (w[2] if dk else 1.0 - w[2])
                    lin = ((i0[0] + di) * bn[1] + (i0[1] + dj)) * bn[2] + (i0[2] + dk)
                    for m, a in enumerate(flat):
                        vals[m] = vals[m] + wt * jnp.take(a, lin)
        p, pt, g = vals[0], vals[1], vals[2:]
        if dcoef is not None:          # S2: the volume-constrained shift, a series of its own modes
            md = (dcoef.shape[0] - 1) // 2
            p = p - jnp.dot(basis(x, md), dcoef)
            pt = pt - jnp.dot(dbasis(x, md), dcoef) / period
        gn = jnp.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
        if raw:
            return p, pt, gn
        gs = jnp.maximum(gn, 1e-6)
        nrm = tuple(jnp.where(inbox, gc / gs, 0.0) for gc in g)
        d = jnp.where(inbox, renormalised_distance(p, gn, near), -BG_MARGIN)
        vn = jnp.where(inbox, -pt / jnp.maximum(gn, 0.5), 0.0)
        return d, nrm, tuple(vn * c for c in nrm)

    return part


def _cylinder(origin, p0, a, r, s0, s1):
    """Fluid inside a cylinder of radius ``r`` about the line p0 + s a, s0 <= s <= s1."""
    def part(points, t):
        y = _local(points, origin)
        q = [y[e] - p0[e] for e in range(3)]
        s = q[0] * a[0] + q[1] * a[1] + q[2] * a[2]
        perp = [q[e] - s * a[e] for e in range(3)]
        rho = jnp.sqrt(perp[0] ** 2 + perp[1] ** 2 + perp[2] ** 2)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        z = jnp.zeros_like(rho)
        zero = (z, z, z)
        radial = (r - rho, tuple(-c / rs for c in perp), zero)
        lower = (s - s0, tuple(z + a[e] for e in range(3)), zero)
        upper = (s1 - s, tuple(z - a[e] for e in range(3)), zero)
        return dfm.intersect(lambda pp, tt: radial, lambda pp, tt: lower, lambda pp, tt: upper)(points, t)
    return part


def _sphere(origin, c, r):
    def part(points, t):
        y = _local(points, origin)
        q = [y[e] - c[e] for e in range(3)]
        rho = jnp.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        return r - rho, tuple(-c_ / rs for c_ in q), _zeros(points)
    return part


def _ring(origin, c, a, s_c, half, r_in, r_out):
    """A solid annular slab (positive inside) about the axis c + s a: |s - s_c| < half, r_in(t) < rho < r_out; its
    material moves radially at r_in'(t) when ``r_in`` is a function of t."""
    def part(points, t):
        y = _local(points, origin)
        q = [y[e] - c[e] for e in range(3)]
        s = q[0] * a[0] + q[1] * a[1] + q[2] * a[2]
        perp = [q[e] - s * a[e] for e in range(3)]
        rho = jnp.sqrt(perp[0] ** 2 + perp[1] ** 2 + perp[2] ** 2)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        er = tuple(p_ / rs for p_ in perp)
        z = jnp.zeros_like(rho)
        if callable(r_in):
            r, dr = jax.jvp(r_in, (jnp.asarray(t, dtype=jnp.float64),), (jnp.asarray(1.0, dtype=jnp.float64),))
        else:
            r, dr = r_in, 0.0
        v = tuple(dr * c_ for c_ in er)
        ds = s - s_c
        slab = (half - jnp.abs(ds), tuple(-jnp.sign(ds) * (z + a[e]) for e in range(3)), v)
        outer = (r_out - rho, tuple(-c_ for c_ in er), v)
        inner = (rho - r, er, v)
        return dfm.intersect(lambda pp, tt: slab, lambda pp, tt: outer, lambda pp, tt: inner)(points, t)
    return part


def body(case, lay, tables):
    """The fluid at time t: (LV cavity or either valve's pipes), outside the ring plates and the irises."""
    if lay.get("step", 1) == 2:
        return _body_s2(case, lay, tables)
    origin, h = lay["origin"], lay["h"]
    e0 = np.array([1.0, 0.0, 0.0])
    fluid = [lv_part(case, lay, tables)]
    solids = []
    for which, name in enumerate(("mitral", "aortic")):
        p = lay["pipes"][name]
        n, r = p["n"], p["R"]
        fluid.append(_cylinder(origin, p["start"], n, r, 0.0, PIPE_START + OBLIQUE))
        fluid.append(_sphere(origin, p["knee"], r))
        fluid.append(_cylinder(origin, p["knee"], e0, r, 0.0, lay["top"] - p["knee"][0] + 1.0))
        half = 0.5 * PLATE_THICK * h
        solids.append(_ring(origin, p["c"], n, half, half, p["inner"], r + PLUG_MARGIN))
        outer = r + PLUG_MARGIN
        top_c = np.array([lay["top"], p["knee"][1], p["knee"][2]])

        def r_in(t, which=which, outer=outer):
            o = opening(case, t)[which]
            return jnp.where(o > 0.0, FIRST_HOLE + o * (outer - FIRST_HOLE), -IRIS_OVER)

        solids.append(_ring(origin, top_c, e0, 0.0, IRIS_THICK, r_in, outer))
    return dfm.intersect(dfm.union(*fluid), *[dfm.solid(s) for s in solids])


def vessel_part(lay, tables):
    """S2: the left atrium and the aorta (fluid inside), static, from their distance table (trilinear, as
    :func:`lv_part`; outside the table's box the value is -BG_MARGIN)."""
    tab = tables["vessel"]
    lo, hb, bn = lay["vbg_lo"], lay["bg_h"], lay["vbg_n"]
    origin = lay["origin"]
    near = 3.0 * hb

    def part(points, t):
        y = _local(points, origin)
        f = [(y[e] - lo[e]) / hb for e in range(3)]
        inbox = (f[0] >= 0.0) & (f[0] <= bn[0] - 1) & (f[1] >= 0.0) & (f[1] <= bn[1] - 1) \
            & (f[2] >= 0.0) & (f[2] <= bn[2] - 1)
        i0 = [jnp.clip(jnp.floor(f[e]), 0, bn[e] - 2).astype(jnp.int32) for e in range(3)]
        w = [jnp.clip(f[e] - i0[e], 0.0, 1.0) for e in range(3)]
        flat = [tab[m].reshape(-1) for m in range(4)]
        vals = [0.0] * 4
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    wt = (w[0] if di else 1.0 - w[0]) * (w[1] if dj else 1.0 - w[1]) * (w[2] if dk else 1.0 - w[2])
                    lin = ((i0[0] + di) * bn[1] + (i0[1] + dj)) * bn[2] + (i0[2] + dk)
                    for m, a in enumerate(flat):
                        vals[m] = vals[m] + wt * jnp.take(a, lin)
        p, g = vals[0], vals[1:]
        gn = jnp.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
        gs = jnp.maximum(gn, 1e-6)
        nrm = tuple(jnp.where(inbox, gc / gs, 0.0) for gc in g)
        d = jnp.where(inbox, renormalised_distance(p, gn, near), -BG_MARGIN)
        return d, nrm, _zeros(points)

    return part


def _shell(origin, tab, box, hb, half):
    """A solid (positive inside) about an open surface: the points nearer to it than ``half`` (a number or a function
    of t), from the surface's unsigned-distance table ``tab`` (4, *n) on the background box ``box``. Its material does
    not move: a wall that is put up and taken down by its thickness. Outside the box the distance is
    taken as the box's margin, which is wider than the wall and the kernel."""
    lo, bn, margin = box["lo"], box["n"], box["margin"]

    def part(points, t):
        y = _local(points, origin)
        f = [(y[e] - lo[e]) / hb for e in range(3)]
        inbox = (f[0] >= 0.0) & (f[0] <= bn[0] - 1) & (f[1] >= 0.0) & (f[1] <= bn[1] - 1) \
            & (f[2] >= 0.0) & (f[2] <= bn[2] - 1)
        i0 = [jnp.clip(jnp.floor(f[e]), 0, bn[e] - 2).astype(jnp.int32) for e in range(3)]
        w = [jnp.clip(f[e] - i0[e], 0.0, 1.0) for e in range(3)]
        flat = [tab[m].reshape(-1) for m in range(4)]
        vals = [0.0] * 4
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    wt = (w[0] if di else 1.0 - w[0]) * (w[1] if dj else 1.0 - w[1]) * (w[2] if dk else 1.0 - w[2])
                    lin = ((i0[0] + di) * bn[1] + (i0[1] + dj)) * bn[2] + (i0[2] + dk)
                    for m, a in enumerate(flat):
                        vals[m] = vals[m] + wt * jnp.take(a, lin)
        du, g = vals[0], vals[1:]
        gs = jnp.maximum(jnp.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2), 1e-6)
        hf = half(t) if callable(half) else half
        d = hf - jnp.where(inbox, du, margin)
        return d, tuple(jnp.where(inbox, -gc / gs, 0.0) for gc in g), _zeros(points)

    return part


def _beyond(origin, c, a, r):
    """A solid (positive inside): the points farther than ``r`` from the axis c + s a."""
    def part(points, t):
        y = _local(points, origin)
        q = [y[e] - c[e] for e in range(3)]
        s = q[0] * a[0] + q[1] * a[1] + q[2] * a[2]
        perp = [q[e] - s * a[e] for e in range(3)]
        rho = jnp.sqrt(perp[0] ** 2 + perp[1] ** 2 + perp[2] ** 2)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        return rho - r, tuple(p_ / rs for p_ in perp), _zeros(points)
    return part


def _lid(origin, knee, r, side_pos, half):
    """A solid (positive inside): the slab |y2 - side_pos| < half(t) within radius ``r`` of the straight outlet pipe's
    axis (along axis 2 through ``knee``); at rest. The lid of an outlet at its open side."""
    def part(points, t):
        y = _local(points, origin)
        q0, q1 = y[0] - knee[0], y[1] - knee[1]
        rho = jnp.sqrt(q0 ** 2 + q1 ** 2)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        z = jnp.zeros_like(rho)
        ds = y[2] - side_pos
        slab = (half(t) - jnp.abs(ds), (z, z, -jnp.sign(ds)), _zeros(points))
        disk = (r - rho, (-q0 / rs, -q1 / rs, z), _zeros(points))
        return dfm.intersect(lambda pp, tt: slab, lambda pp, tt: disk)(points, t)
    return part


def _body_s2(case, lay, tables):
    """S2, revisions S2-1 and S2-2: the fluid is LV(t) (the filtered series with the
    volume-constrained shift), or the left atrium and aorta with their annulus skirts, or the outlet pipes; outside
    the two valve walls (each up while its valve is closed, :func:`_shell` about the data's valve surface), the lids
    of the outlets of the closed side (:func:`_lid`) and the mitral orifice's wall while the valve is open
    (MITRAL_OPEN: the open leaflets)."""
    origin, h, hb = lay["origin"], lay["h"], lay["bg_h"]
    e2 = np.array([0.0, 0.0, 1.0])
    eps = EPS_CELLS * h
    fluid = [lv_part(case, lay, tables), vessel_part(lay, tables)]
    solids = []
    for which, name in enumerate(("mitral", "aortic")):
        full = VALVE_HALF_CELLS * h

        def half(t, which=which, full=full):       # -eps when open (no trace in the kernel), the full value closed
            return (1.0 - opening(case, t)[which]) * (full + eps) - eps

        solids.append(_shell(origin, tables["valve_" + name], lay["valves"][name], hb, half))
    full_f = PLATE_HALF_CELLS * h

    def half_f(t):
        return opening(case, t)[0] * (full_f + eps) - eps

    solids.append(_shell(origin, tables["valve_funnel"], lay["valves"]["funnel"], hb, half_f))
    for o in lay["outlets"]:
        n, r = np.asarray(o["n"]), o["R"]
        fluid.append(_cylinder(origin, o["start"], n, r, 0.0, OUTLET_IN + OUTLET_OBLIQUE))
        fluid.append(_sphere(origin, o["knee"], r))
        fluid.append(_cylinder(origin, o["knee"], o["side"] * e2, r, 0.0, o["straight"]))
        which = 1 if o["vessel"] == "aorta" else 0       # the aorta's end shuts with the aortic valve, the veins
        full_l = LID_HALF_CELLS * h                      # with the mitral valve

        def half_l(t, which=which, full_l=full_l):
            return (1.0 - opening(case, t)[which]) * (full_l + eps) - eps

        side_pos = lay["sides"]["high" if o["side"] > 0 else "low"]
        solids.append(_lid(origin, np.asarray(o["knee"]), r + PLUG_MARGIN, side_pos, half_l))
    return dfm.intersect(dfm.union(*fluid), *[dfm.solid(s) for s in solids])


def conditions():
    wall = bd.Side("wall")
    if STEP == 2:           # S2: the outlet pipes end on both axis-2 sides
        out = bd.Side("outflow", speed=1.0, backflow=True)
        return ((wall, wall), (wall, wall), (out, out))
    return ((wall, bd.Side("outflow", speed=1.0, backflow=True)), (wall, wall), (wall, wall))


def time_step(case, lay) -> float:
    """Courant ``COURANT`` on the faster of the two jets through the plates' openings at the flow-rate peaks."""
    jet = max(case["q_max"] / case["mitral"]["open_area"], -case["q_min"] / case["aortic"]["open_area"])
    return COURANT * lay["h"] / jet


# ------------------------------------------------------------------ the device


def measure_fn(grid, make_body, eps_cells: float = EPS_CELLS):
    """:func:`fluidcraft.ref.prescribed_deforming.measure` as a compiled function ``fn(t, tables, faces, centres)`` that takes the
    grid's face and centre points as arguments, with those points (on the device). As constants of the compiled
    function (``dfm.measure`` under ``jax.jit``) every part that depends on the points alone is folded when compiling:
    with the S2 body on G1 that took about 30 minutes and 69 GB of host memory."""
    from fluidcraft.ref.bdim import immersion
    from fluidcraft.ref.bdim import divergence_source

    eps = eps_cells * grid.h
    faces = tuple(tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(grid.ndim))
    centres = tuple(jnp.asarray(p) for p in grid.centres())

    def fn(t, tables, faces, centres):
        part = make_body(tables)
        distance, normal, velocity = [], [], []
        for d in range(grid.ndim):
            dist, n, b = part(faces[d], t)
            distance.append(dist)
            normal.append(n)
            velocity.append(b[d])
        sigma = divergence_source(tuple(velocity), part(centres, t)[0], eps, grid.h)
        return immersion(distance, normal, velocity, eps, sigma)

    return jax.jit(fn), faces, centres


def _device_class():
    from fluidcraft.cuda.deform3d import Deform3D

    class LV2Deform(Deform3D):
        """:class:`Deform3D` whose geometry is computed by a function that takes the tables as arguments.

        The base class compiles ``measure(grid, body, t)`` with the body as a closure; the Fourier tables would then be
        compiled in as constants (gigabytes). Here the base class is built with an all-fluid placeholder (it only sets
        the hierarchy's shape, which on a bounded grid does not depend on the geometry, and every step rebuilds the
        weights and the hierarchy from the uploaded geometry), and ``_measure`` is replaced by a function compiled with
        the tables as an argument.
        """

        def __init__(self, grid, nu, dt, bc, make_body, tables, **kw):
            def fluid(points, t):
                return jnp.ones_like(points[0]), _zeros(points), _zeros(points)

            super().__init__(grid, nu, dt, bc, fluid, **kw)
            eps = self.eps_cells
            self.tables = tables
            if STEP == 2:      # the points as arguments too (:func:`measure_fn`); step 1 stays as it was run
                self._jm, faces, centres = measure_fn(grid, make_body, eps)
                self._points = (faces, centres)
                self._measure = lambda t: self._jm(t, self.tables, *self._points)
            else:
                self._jm = jax.jit(lambda t, tab: dfm.measure(grid, make_body(tab), t, eps))
                self._measure = lambda t: self._jm(t, self.tables)

    return LV2Deform


def device_solver(case, lay, tables, t0: float = 0.0, host: bool = False, device_copy: bool = True,
                  maxiter: int = MAXITER, hist_cap: int = 65536, mg_dtype=np.float64, cg_mode=None):
    """The device solver; ``cg_mode`` ("verify", "compute"; None: tol = TOL as before) sets the CG tolerance."""
    cls = _device_class()
    kw = {}
    if (CG_STAG is not None or CG_ACCEPT is not None) and cg_mode is not None:
        from fluidcraft.cuda.cg_guard import cg_mode as _mode

        kw["_cg"] = (int(CG_STAG if CG_STAG is not None else 20),
                     float(CG_ACCEPT if CG_ACCEPT is not None else _mode(cg_mode)["accept"]))
    return cls(lay["grid"], NU, time_step(case, lay), conditions(), lambda tab: body(case, lay, tab), tables,
               eps_cells=EPS_CELLS, convection=CONVECTION, tol=TOL, mg_dtype=mg_dtype, host=host, t0=t0,
               device_copy=device_copy, hist_cap=hist_cap, maxiter=maxiter, cg_mode=cg_mode, **kw)


def cg_record(dev, stopped=None) -> dict:
    """What a run records about its CG: mode, tolerance, layer-2 acceptance factor,
    every layer-2 acceptance (step, solve, best residual, iterations) and a layer-3 stop."""
    ev = list(getattr(getattr(dev, "cg", None), "events", []))
    acc = [e for e in ev if e.get("accepted")]
    return {"mode": getattr(dev, "cg_mode", "explicit"), "tol": float(dev.tol),
            "accept": float(getattr(dev, "cg_accept", 100.0)), "stag_k": CG_STAG, "layer2_count": len(acc),
            "layer2_worst": max((e["best_relres"] for e in acc), default=None), "events": ev, "layer3": stopped}


# ------------------------------------------------------------------ S1-G: geometry criteria (reference layer)


def regions_s2(imm, grid) -> dict:
    """S2-G5: the live regions (as :func:`components`), how many of them reach an open side (a live cell in the first
    or last interior layer along axis 2), and the dead islands."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from fluidcraft.ref.poisson import dead_cells

    mu = [np.asarray(m) for m in bd.poisson_weights(imm, grid)]
    dead = np.asarray(dead_cells([jnp.asarray(m) for m in mu]))
    live = ~dead
    n = live.size
    ids = np.arange(n).reshape(live.shape)
    rows, cols = [], []
    for d in range(3):
        ok = (mu[d] > 0.0) & live & np.roll(live, 1, axis=d)
        rows.append(ids[ok])
        cols.append(np.roll(ids, 1, axis=d)[ok])
    g = coo_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    lab = lab.reshape(live.shape)
    regions = np.unique(lab[live])
    gz = grid.ghost[2]
    edge = np.zeros(live.shape, bool)
    edge[:, :, gz] = True
    edge[:, :, live.shape[2] - 1 - gz] = True
    open_regions = np.unique(lab[live & edge])
    sizes = {int(r): int(np.sum(lab[live] == r)) for r in regions}
    dl, nd = ndimage.label(dead)
    touch = set(np.unique(dl[dead & ~grid.cell_mask()]).tolist())
    islands = [k for k in range(1, nd + 1) if k not in touch]
    return {"live_regions": int(len(regions)), "open_regions": int(len(np.intersect1d(regions, open_regions))),
            "region_sizes": sorted(sizes.values(), reverse=True), "dead_islands": int(len(islands)),
            "live_cells": int(live.sum())}


def run_geom2(data: str, cache: str | None, out_dir: str | None = None, level: str = "G1") -> dict:
    """S2-G1, S2-G2, S2-G5 on ``level``: the closed vessel meshes and the LV frames, the volume-
    constrained shift, and the live regions at the frame times, the ramp midpoints, mid-diastole and mid-systole."""
    t_start = time.time()
    case = load_case(data)
    ves = case["vessels"]
    res = {"case": case_summary(case)}
    g1 = [dict(mesh_checks(v, f), file=name) for (v, f), name in zip(case["frames"], case["frame_files"])]
    vchk = {k: {kk: vv for kk, vv in c.items()} for k, c in ves["checks"].items()}
    expected = {"left-atrium": 5, "aorta": 2}
    res["S2-G1"] = {"frames_ok": all(r["ok"] for r in g1), "vessels": vchk,
                    "outlets": [{k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in o.items()}
                                for o in ves["outlets"]]}
    res["S2-G1"]["valves"] = case["valves"]["checks"]
    res["S2-G1"]["ok"] = bool(res["S2-G1"]["frames_ok"] and all(c["ok"] and c["openings"] == expected[k]
                                                                for k, c in vchk.items())
                              and all(c["ok"] for c in case["valves"]["checks"].values()))
    lay = layout(case, level)
    res["layout"] = layout_summary(lay)
    tab = build_tables(case, lay, cache)
    res["S2-G2"] = dict(tab["shift"], limit=1e-3, ok=bool(tab["shift"]["after_max"] <= 1e-3))
    res["min_wall"] = tab.get("min_wall")
    measure, faces, centres = measure_fn(lay["grid"], lambda tb: body(case, lay, tb))

    def make(t, tb):
        return measure(t, tb, faces, centres)
    n = len(case["frames"])
    sc = case["schedule"]
    times = [("frame", (j / n) * case["T"]) for j in range(n)]
    times += [("ramp", ((s + 0.5 * sc["ramp"]) % 1.0) * case["T"]) for nm in ("mitral", "aortic") for s in sc[nm]]
    ed, es = case["ed_phase"], case["es_phase"]
    mid_dia = (es + 0.5 * ((ed - es) % 1.0)) % 1.0
    mid_sys = (ed + 0.5 * ((es - ed) % 1.0)) % 1.0
    times += [("mid-diastole", mid_dia * case["T"]), ("mid-systole", mid_sys * case["T"])]
    rows, slices = [], []
    k_mid = mid_index(lay)
    tables = table_args(tab)
    keep = {}
    for kind, t in times:
        imm = make(jnp.asarray(t), tables)
        row = regions_s2(imm, lay["grid"])
        m, a = (float(o) for o in opening(case, t))
        row.update({"kind": kind, "phase": t / case["T"], "mitral": m, "aortic": a})
        # both valves fully one way: two regions (LV + LA with the veins, and the aorta; or the LA with the veins,
        # and LV + aorta); inside a ramp one or two
        settled = (m in (0.0, 1.0)) and (a in (0.0, 1.0))
        row["regions_expected"] = [2] if settled else [1, 2]
        row["ok"] = bool(row["live_regions"] in row["regions_expected"] and row["open_regions"] == row["live_regions"]
                         and row["dead_islands"] == 0)
        rows.append(row)
        slices.append(np.asarray(imm.mu0[0])[:, :, k_mid])
        if kind in ("mid-diastole", "mid-systole"):
            keep[kind] = np.asarray((imm.mu0[0] + imm.mu0[1] + imm.mu0[2]) / 3.0).astype(np.float32)
    res["S2-G5"] = {"rows": rows, "ok": all(r["ok"] for r in rows)}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, f"geom2_{level}_mid.npz"), mu0=np.stack(slices),
                            phase=np.asarray([t / case["T"] for _, t in times]), h=lay["h"], origin=lay["origin"],
                            ghost=np.asarray(GHOST))
        np.savez_compressed(os.path.join(out_dir, f"geom2_{level}_fluid.npz"), h=lay["h"], origin=lay["origin"],
                            ghost=np.asarray(GHOST), **{k.replace("-", "_"): v for k, v in keep.items()})
    res["passed"] = {"S2-G1": res["S2-G1"]["ok"], "S2-G2": res["S2-G2"]["ok"], "S2-G5": res["S2-G5"]["ok"]}
    res["seconds"] = time.time() - t_start
    return res


def mid_index(lay) -> int:
    """Stored index along axis 2 of the cell layer through the local plane y2 = 0 (both valve centres lie near it)."""
    return int(round(lay["origin"][2] / lay["h"] + GHOST[2] - 0.5))


def case_summary(case) -> dict:
    s = {k: case[k] for k in ("data", "sha", "D_m", "U_mps", "T", "modes", "ed_phase", "es_phase", "q_max", "q_min",
                              "q_ref", "frame_times_listed", "saddle_D")}
    s["volumes_D3"] = case["volumes"].tolist()
    s["volumes_ml"] = (case["volumes"] * case["D_m"] ** 3 * 1e6).tolist()
    s["schedule"] = case["schedule"]
    for name in ("mitral", "aortic"):
        s[name] = {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in case[name].items()}
    s["rot"] = case["rot"].tolist()
    s["period_s"] = PERIOD_S
    s["Re"] = RE
    if "filter" in case:
        s["filter"] = case["filter"]
        s["mitral_open"] = MITRAL_OPEN
        s["shift_modes"] = SHIFT_MODES
        s["orifice_c"] = {k: np.asarray(case["valves"][k]["orifice_c"]).tolist() for k in ("mitral", "aortic")}
    return s


def layout_summary(lay) -> dict:
    return {"level": lay["level"], "per_d": lay["per_d"], "h": lay["h"], "stored": list(lay["stored"]),
            "cells": list(lay["cells"]), "origin": lay["origin"].tolist(), "top": lay["top"],
            "bg_n": list(lay["bg_n"]), "bg_h": lay["bg_h"],
            "pipes": {k: {kk: (np.asarray(vv).tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in p.items()}
                      for k, p in lay["pipes"].items()},
            "step": lay.get("step", 1),
            "outlets": [{k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in o.items()}
                        for o in lay.get("outlets", [])],
            "sides": lay.get("sides"), "vbg_n": list(lay["vbg_n"]) if "vbg_n" in lay else None,
            "valves": {k: {"lo": np.asarray(b["lo"]).tolist(), "n": list(b["n"]), "margin": b["margin"]}
                       for k, b in lay.get("valves", {}).items()}}


# ------------------------------------------------------------------ the runs (S1-A, S1-G4, S1-P, S1-R)


def _centres(u):
    return tuple(0.5 * (u[d] + np.roll(u[d], -1, axis=d)) for d in range(3))


def probe_points(case, lay, name: str, n_r: int = 8, n_t: int = 32):
    """Points (grid index coordinates of the cell centres) and weights of the valve-velocity disk of ``name``:
    radius PROBE_RADIUS_MM, PROBE_DIST_MM downstream (into the LV for the mitral valve, into the aorta for the aortic
    one), normal to the valve axis."""
    vv = case[name]
    n = np.asarray(vv["n"])
    dist = PROBE_DIST_MM * 1e-3 / case["D_m"]
    centre = vv["c"] + (-dist if name == "mitral" else dist) * n
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    rad = PROBE_RADIUS_MM * 1e-3 / case["D_m"]
    pts, wts = [], []
    for i in range(n_r):                                   # midpoint rule in r (area weights r dr dtheta)
        r = (i + 0.5) / n_r * rad
        for j in range(n_t):
            th = 2.0 * np.pi * j / n_t
            pts.append(centre + r * (np.cos(th) * t1 + np.sin(th) * t2))
            wts.append(r)
    pts = np.asarray(pts) + lay["origin"]
    idx = pts / lay["h"] + np.asarray(GHOST) - 0.5
    w = np.asarray(wts)
    return idx.T, w / w.sum()


def probe_speed(uc, probe) -> float:
    from scipy.ndimage import map_coordinates

    idx, w = probe
    mag = np.sqrt(sum(map_coordinates(c, idx, order=1, mode="nearest") ** 2 for c in uc))
    return float(np.sum(w * mag))


def frame_quantities(u, imm, grid, nu, cavity, k_mid) -> dict:
    """Kinetic energy and dissipation (mu0-weighted), their LV-cavity share (cells inside the LV surface), mid slices."""
    h = grid.h
    mu0 = [np.asarray(m) for m in imm.mu0]
    ke = 0.5 * h ** 3 * sum(float(np.sum(mu0[d] * u[d] * u[d])) for d in range(3))
    uc = _centres(u)
    fluid_c = (mu0[0] + mu0[1] + mu0[2]) / 3.0
    grads = [[(np.roll(uc[a], -1, axis=b) - np.roll(uc[a], 1, axis=b)) / (2.0 * h) for b in range(3)] for a in range(3)]
    s2 = sum(0.25 * (grads[a][b] + grads[b][a]) ** 2 for a in range(3) for b in range(3))
    diss_c = 2.0 * nu * h ** 3 * fluid_c * s2
    ke_c = 0.5 * h ** 3 * fluid_c * (uc[0] ** 2 + uc[1] ** 2 + uc[2] ** 2)
    w2 = grads[1][0] - grads[0][1]
    q = 0.0
    for a in range(3):
        for b in range(3):
            om = 0.5 * (grads[a][b] - grads[b][a])
            sa = 0.5 * (grads[a][b] + grads[b][a])
            q = q + 0.5 * (om * om - sa * sa)
    return {"ke": ke, "dissipation": float(np.sum(diss_c)), "ke_cavity": float(np.sum(np.where(cavity, ke_c, 0.0))),
            "dissipation_cavity": float(np.sum(np.where(cavity, diss_c, 0.0))), "uc": uc,
            "mid_u0": uc[0][:, :, k_mid], "mid_u1": uc[1][:, :, k_mid], "mid_w2": w2[:, :, k_mid],
            "mid_fluid": fluid_c[:, :, k_mid], "q": q * (fluid_c > 0.5)}


def save_dense(folder: str, idx: int, u, imm, t: float, case, step: int) -> None:
    """One dense 3D frame: the cell-centred velocity (fp16; zero where the fluid fraction is at most 1/2), the fluid
    fraction (uint8, 255 = fluid), t, step, phase, volume and the valve openings."""
    os.makedirs(folder, exist_ok=True)
    uc = _centres([np.asarray(c) for c in u])
    mu0 = [np.asarray(m) for m in imm.mu0]
    fl = (mu0[0] + mu0[1] + mu0[2]) / 3.0
    keep = fl > 0.5
    np.savez_compressed(os.path.join(folder, f"d{idx:06d}.npz"), t=t, step=step,
                        phase=(t / case["T"]) % 1.0, volume=float(volume(case, t)),
                        opening=np.asarray([float(v) for v in opening(case, t)]),
                        u=np.stack([np.where(keep, c, 0.0).astype(np.float16) for c in uc]),
                        fluid=np.round(np.clip(fl, 0.0, 1.0) * 255.0).astype(np.uint8))


def run(data: str, cache: str | None, level: str, cycles: float, out_dir: str, budget: float = 1e9,
        resume: str | None = None, snap: float = 0.01, q_every: int = 5, cg: str = CG_DEFAULT,
        dense: float = 0.0) -> dict:
    """``cycles`` cycles on ``level`` from rest START_AFTER_ES after the end of systole; a frame every ``snap`` T; a
    checkpoint when the ``budget`` (seconds of stepping) runs out and every 5 frames (``checkpoint_last.npz``). With
    ``dense`` > 0 the last ``dense`` cycles also save a full 3D frame every nsnap // 2 steps (about 0.005 T) in
    ``dense/`` (:func:`save_dense`; for the 3D pictures and movies)."""
    os.makedirs(out_dir, exist_ok=True)
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    case = load_case(data)
    lay = layout(case, level)
    tab = build_tables(case, lay, cache)
    tables = table_args(tab)
    grid, dt, period = lay["grid"], time_step(case, lay), case["T"]
    t_start = (case["es_phase"] + START_AFTER_ES) * period
    t_end = t_start + cycles * period
    if resume:
        ck = np.load(resume)
        t0, step0 = float(ck["t"]), int(ck["step"])
        u0 = tuple(ck[f"u{d}"] for d in range(3))
        phi0 = ck["phi"]
    else:
        t0, step0 = t_start, 0
        u0 = tuple(np.zeros(grid.shape) for _ in range(3))
        phi0 = None
    dev = device_solver(case, lay, tables, t0=t0 + dt, cg_mode=cg)
    dev.set_state(u0, phi0, t0, step0)
    stopped = None
    centres = tuple(jnp.asarray(c) for c in grid.centres())
    lvd = jax.jit(lambda t, tb, pts: lv_part(case, lay, tb)(pts, t)[0])
    probes = {name: probe_points(case, lay, name) for name in ("mitral", "aortic")}
    k_mid = mid_index(lay)
    hist_path = os.path.join(out_dir, "history.npz")
    hist = {} if not resume or not os.path.exists(hist_path) else {k: list(v) for k, v in np.load(hist_path).items()}
    series_path = os.path.join(out_dir, "series.json")
    series = json.load(open(series_path)) if resume and os.path.exists(series_path) else []
    nsnap = max(1, int(round(snap * period / dt)))
    nd = max(1, nsnap // 2)
    t_dense = t_end - dense * period if dense > 0.0 else math.inf
    dense_dir = os.path.join(out_dir, "dense")
    wall0 = time.time()
    step = step0
    status = "done"
    while dev.t < t_end - 0.5 * dt:
        n = min(nsnap - (step % nsnap), int(math.ceil((t_end - dev.t) / dt - 1e-9)))
        if dev.t >= t_dense - 0.5 * dt - nd * dt:
            n = min(n, nd - (step % nd))
        try:
            dev.advance(n)
        except Exception as e:  # noqa: BLE001  M-CG layer 3 (CGStagnation): the run stops, its state is not usable
            if type(e).__name__ != "CGStagnation":
                raise
            stopped = {"message": str(e), "step_before": step}
            status = "cg_layer3"
            break
        step += n
        for key, v in dev.history(n).items():
            hist.setdefault(key, []).extend(np.asarray(v).tolist())
        if step % nd == 0 and dev.t >= t_dense - 0.5 * dt:
            u, _ = dev.state()
            save_dense(dense_dir, step // nd, u, dev.imm, dev.t, case, step)
        if step % nsnap == 0:      # the frame of every snap T (series, mid-plane fields, NaN check, rolling checkpoint);
            u, phi = dev.state()   # with --dense this block had come under the dense condition
            if not all(np.all(np.isfinite(c)) for c in u):
                status = "nan"
                break
            cav = np.asarray(lvd(jnp.asarray(dev.t), tables, centres)) > 0.0
            fq = frame_quantities(u, dev.imm, grid, NU, cav, k_mid)
            idx = step // nsnap
            rec = {"step": step, "t": dev.t, "phase": (dev.t / period) % 1.0, "volume": float(volume(case, dev.t)),
                   "dVdt": float(flow_rate(case, dev.t)), "opening": [float(v) for v in opening(case, dev.t)],
                   "ke": fq["ke"], "dissipation": fq["dissipation"], "ke_cavity": fq["ke_cavity"],
                   "dissipation_cavity": fq["dissipation_cavity"],
                   "v_mitral": probe_speed(fq["uc"], probes["mitral"]),
                   "v_aortic": probe_speed(fq["uc"], probes["aortic"]),
                   "umax": max(float(np.max(np.abs(c))) for c in u)}
            series.append(rec)
            save = {k: fq[k] for k in ("mid_u0", "mid_u1", "mid_w2", "mid_fluid")}
            if idx % q_every == 0:
                save["q"] = fq["q"].astype(np.float32)
            np.savez_compressed(os.path.join(frames_dir, f"f{idx:05d}.npz"), t=dev.t, **save)
            if idx % 5 == 0:
                np.savez(os.path.join(out_dir, "checkpoint_last.npz"), t=dev.t, step=step, phi=phi,
                         **{f"u{d}": u[d] for d in range(3)})
        if time.time() - wall0 > budget:
            status = "budget"
            break
    if stopped is None:  # after a layer-3 stop the last valid state is checkpoint_last.npz
        u, phi = dev.state()
        np.savez(os.path.join(out_dir, "checkpoint.npz"), t=dev.t, step=step, phi=phi,
                 **{f"u{d}": u[d] for d in range(3)})
    np.savez_compressed(hist_path, **{k: np.asarray(v) for k, v in hist.items()})
    json.dump(series, open(series_path, "w"))
    summary = summarize(case, lay, hist, series, dt)
    summary.update({"level": level, "cycles": cycles, "status": status, "t": dev.t, "step": step, "dt": dt,
                    "t_start": t_start, "seconds": time.time() - wall0, "grid": list(grid.shape),
                    "layout": layout_summary(lay), "case": case_summary(case), "cg": cg_record(dev, stopped),
                    "cells": int(np.prod(grid.shape)),
                    "ns_per_cell_step": (time.time() - wall0) / max(step - step0, 1) / float(np.prod(grid.shape)) * 1e9})
    json.dump(summary, open(os.path.join(out_dir, f"lv2_{level}.json"), "w"), indent=1)
    if os.environ.get("FLUIDCRAFT_FIELDS_DIR"):
        from fluidcraft.cases.common import field_snapshots

        try:
            field_snapshots.save("LV2", level, grid, u, p=phi, sdf=np.asarray(dev.imm.dist[0]), time=dev.t)
        except Exception as exc:  # the snapshot is an archive, not a result
            print("field_snapshots.save failed:", exc)
    return summary


def summarize(case, lay, hist, series, dt) -> dict:
    """S1-A (balance, NaN, CG limit), S1-G4 (the wall's discrete flux against dV/dt outside the ramps), S1-P (cycles 2
    and 3), S1-R (valve velocities, VTI, E/A in physical units) from a run's history and series."""
    q_ref, period = case["q_ref"], case["T"]
    out = {}
    if hist:
        side = [np.asarray(hist[f"side{k}"]) for k in (1, 2)]
        ex = [np.abs(np.asarray(hist[f"excess{k}"])) / np.maximum(np.abs(side[k - 1]), q_ref) for k in (1, 2)]
        its = np.concatenate([np.asarray(hist["iters1"]), np.asarray(hist["iters2"])])
        t = np.asarray(hist["t"])
        body_flux = np.asarray(hist["excess2"]) - side[1]
        vc = np.asarray(case["vol_coef"])
        dvdt = np.asarray([dbasis(tt / period, case["modes"], np) @ vc / period for tt in t])
        mask = np.asarray([not in_ramp(case, tt) for tt in t]) & np.isfinite(body_flux)
        dev = np.abs(body_flux - dvdt) / q_ref
        out.update({"excess_rel_max": float(max(np.max(e) for e in ex)), "iters_max": int(np.max(its)),
                    "iters_median": float(np.median(its)), "maxiter_hits": int(np.sum(its >= MAXITER)),
                    "wall_flux_dev_max": float(np.max(dev[mask])) if mask.any() else None,
                    "wall_flux_dev_p99": float(np.percentile(dev[mask], 99)) if mask.any() else None})
    if series:
        ph = np.asarray([r["t"] for r in series]) / period
        t_start = ph[0] - 0.01
        cyc = np.floor(ph - t_start + 1e-9).astype(int)
        ke = np.asarray([r["ke_cavity"] for r in series])
        out["cycles_seen"] = int(cyc.max()) + 1
        if cyc.max() >= 2:
            a, b = ke[cyc == 1], ke[cyc == 2]
            m = min(len(a), len(b))
            out["S1-P_ke_cavity_linf_rel"] = float(np.max(np.abs(a[:m] - b[:m])) / max(np.max(b[:m]), 1e-300))
        last = cyc == cyc.max()
        u_mps = case["U_mps"]
        tsec = np.asarray([r["t"] for r in series]) / period * PERIOD_S
        vm = np.asarray([r["v_mitral"] for r in series]) * u_mps
        va = np.asarray([r["v_aortic"] for r in series]) * u_mps
        op = np.asarray([r["opening"] for r in series])
        sel = last
        dts = np.gradient(tsec)
        sys_ = sel & (op[:, 1] > 0.5)
        dia_ = sel & (op[:, 0] > 0.5)
        out["S1-R"] = {"cycle": int(cyc.max()), "v_aortic_peak_mps": float(va[sys_].max()) if sys_.any() else None,
                       "v_mitral_peak_mps": float(vm[dia_].max()) if dia_.any() else None,
                       "VTI_sys_cm": float(np.sum(va[sys_] * dts[sys_]) * 100.0),
                       "VTI_dia_cm": float(np.sum(vm[dia_] * dts[dia_]) * 100.0),
                       "E_over_A": e_over_a(ph[dia_] % 1.0, vm[dia_], case)}
        out["ke_cavity_mean_last"] = float(np.mean(ke[last]))
        out["ke_cavity_max_last"] = float(np.max(ke[last]))
    return out


def e_over_a(phase, v, case):
    """Ratio of the two diastolic peaks of the mitral speed: the largest before and after the middle of diastole."""
    if len(v) < 4:
        return None
    es, ed = case["es_phase"], case["ed_phase"]
    span = (ed - es) % 1.0
    rel = ((phase - es) % 1.0) / span
    first, second = v[rel < 0.5], v[rel >= 0.5]
    if not len(first) or not len(second) or second.max() <= 0.0:
        return None
    return float(first.max() / second.max())


CASES = ("geometry", "run")


def main(argv=None) -> int:
    import argparse

    global STEP, TIME_FILTER, RE, NU, CG_STAG, CG_ACCEPT
    jax.config.update("jax_enable_x64", True)
    ap = argparse.ArgumentParser(prog="fluidcraft.cases.bodies.left_heart_3d")
    ap.add_argument("case", choices=CASES)
    ap.add_argument("--data", required=True, help="the MRI folder of figshare 24615102")
    ap.add_argument("--cache", default=None, help="a folder for the Fourier tables")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", default="G1", choices=sorted(LEVELS))
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--cg", default=None, choices=("verify", "compute"),
                    help="the CG tolerance mode of the device solver (default: CG_DEFAULT)")
    ap.add_argument("--dense", type=float, default=0.0, help="run: the last DENSE cycles save dense 3D frames")
    ap.add_argument("--step", type=int, default=1, choices=(1, 2),
                    help="1: the S1 case; 2: S2-A (left atrium, aorta, outlets, volume-constrained wall; note 9)")
    ap.add_argument("--filter", default=None,
                    help="step 2: the time filter of the frames' series, truncate:K or spline:LAMBDA (TIME_FILTER)")
    ap.add_argument("--mitral", default=MITRAL_OPEN, choices=("funnel",),
                    help="step 2: the mitral orifice's wall while the valve is open (MITRAL_OPEN, the open leaflets)")
    ap.add_argument("--re", type=float, default=None, help="the Reynolds number U D / nu (default RE)")
    ap.add_argument("--cg-stag", type=int, default=None,
                    help="the window of the device's CG stagnation guard in iterations (CG_STAG; default the device's)")
    ap.add_argument("--cg-accept", type=float, default=None,
                    help="the layer-2 acceptance factor of the CG guard in tolerances (CG_ACCEPT; default the mode's)")
    args = ap.parse_args(argv)
    CG_STAG = args.cg_stag
    CG_ACCEPT = args.cg_accept
    if args.re:
        RE = float(args.re)
        NU = 1.0 / RE
    STEP = args.step
    if args.filter:
        kind, par = args.filter.split(":")
        TIME_FILTER = (kind, float(par))
    if args.case == "run":
        res = run(args.data, args.cache, args.level, args.cycles, args.out, args.budget, args.resume,
                  cg=args.cg or CG_DEFAULT, dense=args.dense)
        print(json.dumps({k: v for k, v in res.items() if k not in ("layout", "case")}))
        return 0 if res["status"] in ("done", "budget") else 1
    if STEP != 2:
        ap.error("geometry checks the step-2 case: add --step 2")
    res = run_geom2(args.data, args.cache, os.path.dirname(os.path.abspath(args.out)), args.level)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps(res.get("passed", {})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
