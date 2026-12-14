"""Python side of the 3D Poisson solver in CUDA (``cuda/poisson3d``, extension ``_fluidcraft_poisson3d``).

Solves ``D(w G x) = rhs`` on an all-periodic 3D grid with the CG of
:func:`fluidcraft.ref.poisson.solve_weighted` (float64), preconditioned by one V-cycle with the
structure of :func:`fluidcraft.ref.multigrid.make_vcycle` in float32 (flexible CG, as
:func:`fluidcraft.ref.multigrid.make_vcycle_single`) or float64. The hierarchy is built here by
the reference functions and uploaded once:

* ``mode="full"``: every coarse level by :func:`fluidcraft.ref.multigrid.galerkin` on the whole
  level (as ``make_vcycle``), stored whole;
* ``mode="window"``: the coarse levels of
  :func:`fluidcraft.ref.multigrid.galerkin_levels_window` (same functions, same per-cell
  expressions), stored only on the window of cells whose operator may differ from the
  uniform one of unit weights (:func:`fluidcraft.ref.multigrid.uniform_levels`); with unit
  weights everywhere no coefficient is stored.

The coarsest level is solved with the deflated generalized inverse
(:func:`fluidcraft.ref.multigrid.deflated_inverse`); optionally the levels from ``tail_level``
down are replaced by one dense matrix (:func:`fluidcraft.cuda.step2d.tail_matrix`).
"""

from __future__ import annotations

import functools
import importlib

import jax
import jax.numpy as jnp
import numpy as np

from .. import _backend
from ..ref import multigrid as mg

STENCIL = 125
CENTRE = (2, 2, 2)
HALO = 16  # halo planes above and below a partition (Config::p_halo)


@functools.cache
def extension():
    """The module ``_fluidcraft_poisson3d``, or ``None`` when it is not built."""
    if _backend.reference_forced():
        return None
    try:
        return importlib.import_module("_fluidcraft_poisson3d")
    except ImportError:
        return None


# What the streaming fine-level kernels need per block with their static shared memory (cuda/poisson3d/src/solver.cu,
# choose_fine): below it the solver takes its generic fine level (cuda/poisson3d/src/fine_fallback.cuh).
FINE_NEED = {np.float32: 163104, np.float64: 190048}


def fine_level(mg_dtype=np.float32) -> str:
    """``"streaming"`` or ``"generic"``: the fine level a solver of this V-cycle precision takes on the current
    device, as the CUDA layer chooses it (``FLUIDCRAFT_POISSON3D_FALLBACK`` = 1 or 0 forces it)."""
    import os

    env = os.environ.get("FLUIDCRAFT_POISSON3D_FALLBACK", "")[:1]
    if env == "1":
        return "generic"
    if env == "0":
        return "streaming"
    optin = int(extension().device_info()[2])
    return "generic" if optin < FINE_NEED[np.dtype(mg_dtype).type] else "streaming"


def available() -> bool:
    if extension() is None:
        return False
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def unavailable_reason() -> str:
    if _backend.reference_forced():
        return _backend.REASON
    if extension() is None:
        return "the CUDA extension _fluidcraft_poisson3d is not built (cmake -S cuda -B build)"
    return "no CUDA device"


# --------------------------------------------------------------------------- hierarchy

def level_shapes(shape):
    """Shapes and coarsening flags of the levels of ``make_vcycle`` (fine first)."""
    shapes, flags = [tuple(int(n) for n in shape)], []
    while True:
        f = mg._coarsen_flags(shapes[-1])
        if not any(f):
            break
        flags.append(tuple(bool(x) for x in f))
        shapes.append(tuple(n // 2 if c else n for n, c in zip(shapes[-1], f)))
    flags.append((False, False, False))
    return shapes, flags


def weight_window(mu):
    """``(start, width)`` of the box of faces where some weight differs from 1, or ``None``."""
    off = None
    for m in mu:
        o = np.asarray(m) != 1.0
        off = o if off is None else off | o
    if not off.any():
        return None
    start, width = [], []
    for d in range(off.ndim):
        axes = tuple(e for e in range(off.ndim) if e != d)
        idx = np.nonzero(off.any(axis=axes))[0]
        start.append(int(idx[0]))
        width.append(int(idx[-1] - idx[0] + 1))
    return tuple(start), tuple(width)


def _take_np(a, start, width, axes):
    for axis, s, w in zip(axes, start, width):
        n = a.shape[axis]
        a = np.take(a, (int(s) + np.arange(w)) % n, axis=axis)
    return a


def _region(level, rs, rw):
    """The level's stencil array (window, uniform elsewhere) on ``[rs, rs + rw)`` (periodic).

    The same gathers and select as ``_take(_embed_stencil(win, uniform, start, shape), rs, rw)``
    of the reference.
    """
    win, wstart, uni, shape = level["win"], level["start"], level["uni"], level["shape"]
    if win.size == 0:
        return np.broadcast_to(uni.reshape(uni.shape + (1, 1, 1)), uni.shape + tuple(int(w) for w in rw)).copy()
    gathered, inside = win, None
    for d in range(3):
        n = shape[d]
        idx = (int(rs[d]) + np.arange(rw[d])) % n
        local = (idx - int(wstart[d])) % n
        ok = local < win.shape[3 + d]
        gathered = np.take(gathered, np.where(ok, local, 0), axis=3 + d)
        mask = ok.reshape(tuple(-1 if e == d else 1 for e in range(3)))
        inside = mask if inside is None else inside & mask
    return np.where(inside, gathered, uni.reshape(uni.shape + (1, 1, 1)))


def _full(level):
    """The whole level's stencil array (offsets first) from its window and uniform stencil."""
    return _region(level, (0, 0, 0), level["shape"])


def _window_levels(mu, h, start, window, uniform):
    """:func:`fluidcraft.ref.multigrid.galerkin_levels_window`, keeping each level as its window."""
    periodic = (True, True, True)
    shape = tuple(mu[0].shape)
    out = []
    fine_start, fine_w = [int(s) for s in start], [int(w) for w in window]
    shp, level, prev = shape, 0, None
    while True:
        flags = mg._coarsen_flags(shp)
        if not any(flags):
            break
        cshape = tuple(n // 2 if f else n for n, f in zip(shp, flags))
        cs, cw, rs, rw, keep = [], [], [], [], []
        for d in range(3):
            if flags[d]:
                c_start = fine_start[d] // 2 - mg.GALERKIN_HALO
                c_w = -(-fine_w[d] // 2) + 2 * mg.GALERKIN_HALO + 1
            else:
                c_start, c_w = fine_start[d], fine_w[d]
            if c_w + 4 >= cshape[d]:
                cs.append(0)
                cw.append(cshape[d])
                rs.append(0)
                rw.append(shp[d])
                keep.append(slice(None))
            elif flags[d]:
                cs.append(c_start)
                cw.append(c_w)
                rs.append(2 * c_start - 4)
                rw.append(2 * c_w + 8)
                keep.append(slice(2, 2 + c_w))
            else:
                cs.append(c_start)
                cw.append(c_w)
                rs.append(c_start)
                rw.append(c_w)
                keep.append(slice(None))
        if level == 0:
            region_mu = tuple(jnp.asarray(_take_np(np.asarray(m), rs, rw, range(3))) for m in mu)
            fine = mg.face_stencil(region_mu, h)
        else:
            fine = jnp.asarray(_region(prev, rs, rw))
        coarse = np.asarray(mg.galerkin(fine, periodic, flags))
        coarse = coarse[(slice(None),) * 3 + tuple(keep)]
        prev = {"win": coarse, "start": tuple(c % n for c, n in zip(cs, cshape)), "shape": cshape,
                "uni": np.asarray(uniform[level])}
        out.append(prev)
        fine_start, fine_w = cs, cw
        shp, level = cshape, level + 1
    return out


BLOCK = (2, 4, 8)  # the storage blocks of Config::ctiled (cuda/poisson3d/src/coarse.cuh, locate, kBlockCells)


def block_store(lev: dict, dtype, dedup: bool = True):
    """A coarse level of a whole-level hierarchy (``mode = "full"``) stored by blocks of 2 x 4 x 8 cells
    (``Config::ctiled``), in the cycle precision ``dtype``.

    ``uni`` is the most frequent 125-point stencil among the cells (1, 2, 4) of the blocks (the rule of
    :func:`fluidcraft.cuda.helmholtz3d.tile_store`); a block whose every cell has exactly these coefficients, the diagonal
    ``uni[centre]`` and live 1 (compared in ``dtype``, bit for bit) is marked -1 and not stored: the kernels read
    ``uni`` there, the same numbers. ``dedup``: stored blocks whose 64 cells have the same coefficients, diagonals
    and live values bit for bit share one slot (``tslot`` may name a slot more than once), so a wall's blocks that
    repeat along the wall are stored once. Every cell reads the same numbers as from the whole level, so the
    solve's bits do not change. Returns ``{"uni", "tslot", "coef", "diag", "live", "slots", "blocks_stored"}``, or
    ``None`` when the level does not divide into blocks.
    """
    import hashlib

    dtype = np.dtype(dtype)
    win = lev["win"]
    shape = tuple(int(v) for v in win.shape[3:])
    if any(n % t for n, t in zip(shape, BLOCK)):
        return None
    w = np.asarray(win).reshape((STENCIL,) + shape)
    w = w.astype(dtype, copy=False)
    dg = np.asarray(lev["diag"]).astype(dtype, copy=False)
    lv = np.asarray(lev["live"]).astype(dtype, copy=False)
    firsts = np.ascontiguousarray(w[:, 1::BLOCK[0], 2::BLOCK[1], 4::BLOCK[2]].reshape(STENCIL, -1).T)
    keys, counts = np.unique(firsts.view(np.dtype((np.void, firsts.dtype.itemsize * STENCIL))).ravel(),
                             return_counts=True)
    uni = np.frombuffer(keys[np.argmax(counts)].tobytes(), dtype=dtype).copy()
    # bit patterns, not values (+0 and -0 differ), so a block read from uni gives exactly the stored numbers
    ut = np.uint64 if dtype.itemsize == 8 else np.uint32
    ub = uni.view(ut)
    one = np.array([1], dtype=dtype).view(ut)[0]
    same = (np.ascontiguousarray(dg).view(ut) == ub[STENCIL // 2]) & (np.ascontiguousarray(lv).view(ut) == one)
    for o in range(STENCIL):
        same &= np.ascontiguousarray(w[o]).view(ut) == ub[o]
    nt = tuple(n // t for n, t in zip(shape, BLOCK))
    uniform = same.reshape(nt[0], BLOCK[0], nt[1], BLOCK[1], nt[2], BLOCK[2]).all(axis=(1, 3, 5)).ravel()
    stored = np.flatnonzero(~uniform)
    tslot = np.full(uniform.size, -1, dtype=np.int32)
    ns = int(stored.size)
    if ns == 0:
        return {"uni": uni, "tslot": tslot, "coef": np.zeros(0, dtype), "diag": np.zeros(0, dtype),
                "live": np.zeros(0, dtype), "slots": 0, "blocks_stored": 0}
    # cell indices of the stored blocks, in block order, cells of a block row-major (locate: s * 64 + (a * 4 + b) * 8 + c)
    b0, rem = np.divmod(stored, nt[1] * nt[2])
    b1, b2 = np.divmod(rem, nt[2])
    a, b, c = np.meshgrid(np.arange(BLOCK[0]), np.arange(BLOCK[1]), np.arange(BLOCK[2]), indexing="ij")
    i0 = (b0[:, None] * BLOCK[0] + a.ravel()[None, :]).astype(np.int64)
    i1 = (b1[:, None] * BLOCK[1] + b.ravel()[None, :]).astype(np.int64)
    i2 = (b2[:, None] * BLOCK[2] + c.ravel()[None, :]).astype(np.int64)
    idx = ((i0 * shape[1] + i1) * shape[2] + i2).ravel()
    cell = 64
    rows = np.empty((ns, STENCIL + 2, cell), dtype=dtype)  # per stored block: 125 coefficients, diag, live
    for o in range(STENCIL):
        rows[:, o, :] = w[o].reshape(-1)[idx].reshape(ns, cell)
    rows[:, STENCIL, :] = dg.reshape(-1)[idx].reshape(ns, cell)
    rows[:, STENCIL + 1, :] = lv.reshape(-1)[idx].reshape(ns, cell)
    if dedup:
        first = {}
        slot_of = np.empty(ns, dtype=np.int32)
        keep = []
        for s in range(ns):
            key = hashlib.blake2b(rows[s].tobytes(), digest_size=16).digest()
            hit = first.get(key)
            if hit is not None and np.array_equal(rows[hit].view(np.uint8), rows[s].view(np.uint8)):
                slot_of[s] = slot_of[hit]
                continue
            if hit is None:
                first[key] = s
            slot_of[s] = len(keep)
            keep.append(s)
        uniq = rows[np.asarray(keep, dtype=np.int64)]
    else:
        slot_of = np.arange(ns, dtype=np.int32)
        uniq = rows
    tslot[stored] = slot_of
    slots = int(uniq.shape[0])
    coef = np.ascontiguousarray(np.moveaxis(uniq[:, :STENCIL, :], 1, 0)).reshape(-1)  # [125][slots * 64]
    return {"uni": uni, "tslot": tslot, "coef": coef, "diag": np.ascontiguousarray(uniq[:, STENCIL, :]).reshape(-1),
            "live": np.ascontiguousarray(uniq[:, STENCIL + 1, :]).reshape(-1), "slots": slots, "blocks_stored": ns}


def _finish_level(lev):
    win = lev["win"]
    centre = win[CENTRE]
    live = centre > 0.0
    lev["diag"] = np.where(live, centre, 1.0)
    lev["live"] = live.astype(np.float64)
    return lev


def _drop_coarse(coef):
    """``fluidcraft.ref.multigrid.drop_cells(coef, coarse_live(coef)[1])`` touching only the dropped cells (M-CL 4.11):
    the flags from the centres on the host; nothing dropped, ``coef`` itself; else a copy with the dropped cells' rows
    and entry o of cell c - o (periodic wrap, as the reference's roll) set to zero, the same entries as the reference."""
    n = coef.ndim // 2
    radii = [(s_ - 1) // 2 for s_ in coef.shape[:n]]
    centre = np.asarray(coef[tuple(radii)])
    top = float(centre.max())
    dropped = (centre > 0.0) & np.logical_not(centre > mg.COARSE_LIVE_TAU * top)
    if not dropped.any():
        return coef
    a = np.array(coef)
    shape = centre.shape
    for i in np.argwhere(dropped):
        a[(Ellipsis,) + tuple(int(v) for v in i)] = 0.0
        for offset in np.ndindex(*[2 * r + 1 for r in radii]):
            o = [int(v) - r for v, r in zip(offset, radii)]
            j = tuple((int(i[d]) - o[d]) % shape[d] for d in range(n))
            a[tuple(offset) + j] = 0.0
    return jnp.asarray(a, dtype=coef.dtype)


def _window_or_none(mu, h, shapes):
    """The window levels of :func:`hierarchy3d`, or None when a level has a coarse cell that the coarse live rule
    (fluidcraft.ref.multigrid.coarse_live) drops: its centre is positive and at
    most COARSE_LIVE_TAU times the level's largest. Outside the window every cell has the uniform stencil, so the
    window's centres and the uniform centre decide; with nothing dropped the levels are those of before, bit for bit."""
    shape = tuple(mu[0].shape)
    uniform = mg.uniform_levels(shape, h)
    box = weight_window(mu)
    if box is None:
        return [{"win": np.zeros((5, 5, 5, 0, 0, 0)), "start": (0, 0, 0), "shape": shapes[k],
                 "uni": np.asarray(uniform[k - 1])} for k in range(1, len(shapes))]
    coarse = _window_levels(mu, h, box[0], box[1], uniform)
    for lev in coarse:
        uni_c = float(np.asarray(lev["uni"])[CENTRE])
        win = np.asarray(lev["win"])
        cen = win[CENTRE] if win.size else np.zeros(0)
        top = max(uni_c, float(cen.max()) if cen.size else uni_c)
        if np.any((cen > 0.0) & (cen <= mg.COARSE_LIVE_TAU * top)):
            return None
    return coarse


def hierarchy3d(mu, h: float, mode: str = "window", periodic=(True, True, True)) -> dict:
    """The levels of :func:`fluidcraft.ref.multigrid.make_vcycle` for a 3D grid (all periodic by default).

    Returns ``shapes``, ``flags``, ``coarse`` (per level k >= 1: window ``start``, window
    coefficients ``win`` (5, 5, 5, *width), ``diag``, ``live``, uniform stencil ``uni``,
    ``shape``) and the deflated inverse of the coarsest level (``inverse``, ``null``).
    ``periodic`` (added for the bounded flow) gives the periodic
    directions of the interpolation; with a bounded direction the levels are built whole
    (``mode`` "full"): the boundary faces' zero weights make every window the whole level.
    """
    mu = tuple(np.asarray(m, dtype=np.float64) for m in mu)
    shape = tuple(mu[0].shape)
    shapes, flags = level_shapes(shape)
    if len(shapes) < 2:
        raise NotImplementedError("the grid cannot be coarsened once")
    periodic = tuple(bool(p) for p in periodic)
    if len(periodic) != 3:
        raise ValueError("periodic needs 3 entries")
    if not all(periodic):
        mode = "full"
    if mode == "window" and all(periodic):
        coarse = _window_or_none(mu, h, shapes)
        if coarse is None:  # M-CL: a coarse cell would be dropped; the levels are formed whole, with the removal
            mode = "full"
    if mode == "full":
        coarse, coef = [], None
        mu_j = tuple(jnp.asarray(m) for m in mu)
        for k in range(1, len(shapes)):
            coef = mg.galerkin(mg.face_stencil(mu_j, h) if coef is None else coef, periodic, flags[k - 1])
            coef = _drop_coarse(coef)  # M-CL
            coarse.append({"win": np.asarray(coef), "start": (0, 0, 0), "shape": shapes[k],
                           "uni": np.zeros((5, 5, 5))})
    elif mode == "window":
        pass  # formed above
    else:
        raise ValueError(f"mode must be full or window, got {mode!r}")
    coarse = [_finish_level(lev) for lev in coarse]
    last = coarse[-1]
    full_last = _full(last)
    dense = mg.dense_matrix(jnp.asarray(full_last))
    live_last = (full_last[CENTRE] > 0.0).astype(np.float64).ravel()
    inverse, null = mg.deflated_inverse(dense, jnp.asarray(live_last))
    return {"shapes": shapes, "flags": flags, "coarse": [None] + coarse, "inverse": np.asarray(inverse),
            "null": np.asarray(null), "mode": mode, "periodic": periodic}


def default_tail_level(hier: dict, tail_max: int = 4096):
    """The first coarse level with at most ``tail_max`` cells, if it is not the coarsest (else ``None``)."""
    shapes = hier["shapes"]
    for k in range(1, len(shapes) - 1):
        if int(np.prod(shapes[k])) <= tail_max:
            return k
    return None


def tail3d(hier: dict, start: int) -> np.ndarray:
    """The V-cycle of levels ``start`` and below as a dense matrix (float64)."""
    from .step2d import tail_matrix

    levels = [None] * len(hier["shapes"])
    for k in range(start, len(hier["shapes"])):
        lev = hier["coarse"][k]
        full = _full(lev)
        centre = full[CENTRE]
        live = centre > 0.0
        levels[k] = {"coef": jnp.asarray(full), "diag": jnp.asarray(np.where(live, centre, 1.0)),
                     "live": jnp.asarray(live), "shape": hier["shapes"][k], "coarsen": hier["flags"][k]}
    th = {"levels": levels, "inverse": jnp.asarray(hier["inverse"]), "null": jnp.asarray(hier["null"]),
          "periodic": (True, True, True)}
    return tail_matrix(th, start)


def check_dead_ends(mu, periodic) -> None:
    """On a bounded direction the first and the last layer of cells must be dead (all six weights zero;
    ``fluidcraft/poisson3d/poisson.h``, ``Config::periodic``)."""
    mu = tuple(np.asarray(m) for m in mu)
    live = np.zeros(mu[0].shape, dtype=bool)
    for d, m in enumerate(mu):
        live |= (m != 0.0) | (np.roll(m, -1, axis=d) != 0.0)
    for d, p in enumerate(periodic):
        if not p and np.any(np.take(live, [0, live.shape[d] - 1], axis=d)):
            raise ValueError(f"direction {d} is bounded but its first or last layer of cells has live cells")


# --------------------------------------------------------------------------- solver

class Poisson3D:
    """The CUDA solve of ``D(mu G x) = rhs`` (``mu`` the face weights, all directions periodic by default).

    ``mg_dtype`` is the V-cycle precision (float32: flexible CG); the CG and ``x`` are float64.
    ``tail_level`` replaces the levels from that one down by a dense matrix (``None``: the
    coarsest level's inverse only). ``lz`` is the axis-0 chunk of the fine kernels (0: auto).
    ``periodic``: the periodic directions; a bounded one needs dead first and last layers of
    cells (ghost layers: zero weights on the boundary and ghost faces, as
    :func:`fluidcraft.ref.boundary.poisson_weights`), and no tail matrix.
    """

    def __init__(self, mu, h: float, mg_dtype=np.float32, tol: float = 1e-10, maxiter: int = 500,
                 mode: str = "window", tail_level=None, lz: int = 0, graph: int = 1, hier=None,
                 periodic=(True, True, True), compatible: bool = False, cg=None):
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        mu = tuple(np.ascontiguousarray(m, dtype=np.float64) for m in mu)
        if len(mu) != 3:
            raise NotImplementedError("the CUDA Poisson solver is 3D")
        self.shape = tuple(mu[0].shape)
        self.h = float(h)
        self.dtype = np.dtype(mg_dtype)
        self.periodic = tuple(bool(p) for p in periodic)
        if not all(self.periodic):
            check_dead_ends(mu, self.periodic)
            if tail_level is not None:
                raise NotImplementedError("a tail matrix with bounded directions")
        self.hier = hier if hier is not None else hierarchy3d(mu, h, mode, self.periodic)
        if tuple(self.hier.get("periodic", (True, True, True))) != self.periodic:
            raise ValueError("the hierarchy was built for other periodic directions")
        shapes, flags = self.hier["shapes"], self.hier["flags"]
        nlev = len(shapes)
        wstart, wwidth = [[0, 0, 0]], [[0, 0, 0]]
        for k in range(1, nlev):
            lev = self.hier["coarse"][k]
            wstart.append([int(v) for v in lev["start"]])
            wwidth.append([int(v) for v in lev["win"].shape[3:]])
        cfg = {"n": list(self.shape), "h": self.h, "levels": nlev,
               "lshape": [list(s) for s in shapes], "coarsen": [[int(f) for f in fl] for fl in flags],
               "wstart": wstart, "wwidth": wwidth, "mg_f32": int(self.dtype == np.float32),
               "tol": float(tol), "maxiter": int(maxiter),
               "tail_level": -1 if tail_level is None else int(tail_level), "lz": int(lz), "graph": int(graph)}
        if not all(self.periodic):
            cfg["periodic"] = [int(p) for p in self.periodic]
        if compatible:  # the live constant projected at every iteration (solve_weighted(compatible=True))
            if self.dtype != np.float64:
                raise ValueError("compatible needs the float64 cycle (mg_dtype=np.float64)")
            cfg["compatible"] = 1
        if cg is not None:  # M-CG: (stag_k, accept) of the float64 cycle's guard
            cfg["stag_k"], cfg["accept"] = int(cg[0]), float(cg[1])
        self.cfg = cfg
        self.s = ext.Solver(cfg)
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(self.dtype))
        for d in range(3):
            self.s.set(f"w{d}", mu[d])
        for k in range(1, nlev - 1):
            lev = self.hier["coarse"][k]
            if lev["win"].size:
                self.s.set(f"coef{k}", cast(lev["win"].reshape((STENCIL,) + lev["win"].shape[3:])))
                self.s.set(f"diag{k}", cast(lev["diag"]))
                self.s.set(f"live{k}", cast(lev["live"]))
            self.s.set(f"uni{k}", cast(np.asarray(lev["uni"]).reshape(STENCIL)))
        self.s.set("inv", cast(self.hier["inverse"]))
        self.s.set("null", cast(self.hier["null"]))
        if tail_level is not None:
            tails = self.hier.setdefault("tails", {})
            if int(tail_level) not in tails:
                tails[int(tail_level)] = tail3d(self.hier, int(tail_level))
            self.s.set("tail", cast(tails[int(tail_level)]))
        self.s.prepare()

    @property
    def cells(self) -> int:
        return int(np.prod(self.shape))

    def solve(self, rhs):
        """``(x, iterations, relative residual)`` from ``x = 0``."""
        self.s.set("rhs", np.ascontiguousarray(rhs, dtype=np.float64))
        k = self.s.solve()
        x = self.s.get_f64("x", list(self.shape))
        return x, int(k), float(self.s.relres())

    def cg_log(self) -> list[dict]:
        """M-CG: the solves since construction that stopped without converging."""
        lg = list(self.s.cg_log())
        return [{"seq": int(q[0]), "stop": int(q[1]), "best_relres": float(q[2]), "best_iter": int(q[3]),
                 "iters": int(q[4]), "accepted": bool(q[5])}
                for q in (lg[2 + 6 * e: 8 + 6 * e] for e in range(min(int(lg[1]), 256)))] if lg else []

    def describe(self) -> str:
        return self.s.describe()


def partition_planes(n0: int, parts: int, lz: int) -> list[tuple[int, int]]:
    """``(start, own)`` of each of ``parts`` slabs along axis 0: whole chunks of ``lz``
    planes, as even as possible, the larger slabs first."""
    if n0 % lz:
        raise ValueError("n0 must be a multiple of lz")
    chunks = n0 // lz
    if parts < 1 or parts > chunks:
        raise ValueError(f"{parts} partitions of {chunks} chunks")
    base, extra = divmod(chunks, parts)
    out, start = [], 0
    for p in range(parts):
        own = (base + (1 if p < extra else 0)) * lz
        out.append((start, own))
        start += own
    return out


def local_planes(n0: int, start: int, own: int, halo: int) -> np.ndarray:
    """Global plane of each local plane of a partition (``fluidcraft/poisson3d/poisson.h``, ``Config::part``): the own planes, then the
    ``halo`` planes above, then the ``halo`` planes below, all modulo ``n0``."""
    return (start + np.r_[0:own + halo, -halo:0]) % n0


def _local_window(lev: dict, n0g: int, start: int, own: int, halo: int) -> dict:
    """The part of a coarse level's window that a partition stores (MG2b): the window planes among the partition's
    own and halo planes, which form one run in the local ring (own planes, upper halo, lower halo; the coarse kernels
    take the window start modulo the level, ``coarse::locate``). ``start``/``width`` for the Config and the sliced
    ``win``, ``diag``, ``live`` (``win`` None when the partition holds no window plane)."""
    w = lev["win"]
    if not w.size:
        return {"start": [0, 0, 0], "width": [0, 0, 0], "win": None, "diag": None, "live": None}
    ws = [int(v) for v in lev["start"]]
    width = [int(v) for v in w.shape[3:]]
    glob = local_planes(n0g, start, own, halo)
    nloc = own + 2 * halo
    order = np.r_[own + halo:nloc, 0:own + halo]  # local planes in increasing global order
    off = (glob[order] - ws[0]) % n0g
    inside = off < width[0]
    if not inside.any():
        return {"start": [0, 0, 0], "width": [0, 0, 0], "win": None, "diag": None, "live": None}
    first, last = int(np.argmax(inside)), int(len(inside) - 1 - np.argmax(inside[::-1]))
    if not inside[first:last + 1].all():
        raise NotImplementedError("the window enters a partition in two pieces")
    offs = off[first:last + 1]
    return {"start": [int(order[first]), ws[1], ws[2]], "width": [len(offs), width[1], width[2]],
            "win": np.ascontiguousarray(w[:, :, :, offs]), "diag": np.ascontiguousarray(lev["diag"][offs]),
            "live": np.ascontiguousarray(lev["live"][offs])}


class PoissonPartitions3D:
    """The poisson3d configuration and the uploads of each slab of a grid along axis 0 (``fluidcraft/poisson3d/poisson.h``, ``Config::part``): the slabs (whole
    chunks of ``lz`` planes), the global plane of
    each local plane, one Config dict per slab and, per slab, the named arrays to upload (fine weights with their
    halos of :data:`HALO` planes, the coarse levels: global from ``la`` on, cut to the slab below). Shared by
    :class:`PoissonGroup3D` and the flow's partitions (``fluidcraft.cuda.step3d.FlowGroup3D``)."""

    def __init__(self, mu, h: float, parts: int, lz: int = 32, mg_dtype=np.float32,
                 tol: float = 1e-10, maxiter: int = 500, mode: str = "window", tail_level=None, hier=None,
                 la: int = 1, periodic=(True, True, True), coarse: str = "whole", coarse_dedup: bool = True):
        mu = tuple(np.ascontiguousarray(m, dtype=np.float64) for m in mu)
        # periodic (MG3b): axis 0 periodic; bounded axes 1, 2 take the bounded transfers (Config::periodic)
        self.periodic = tuple(bool(p) for p in periodic)
        if not self.periodic[0] and int(la) != 1:  # MG3c: every coarse level global with a bounded axis 0
            raise NotImplementedError("partitions with a bounded axis 0 need la = 1")
        self.mu = mu
        self.shape = tuple(mu[0].shape)
        self.h = float(h)
        self.dtype = np.dtype(mg_dtype)
        self.halo = HALO
        self.tail_level = tail_level
        self.hier = hier if hier is not None else hierarchy3d(mu, h, mode, self.periodic)
        shapes, flags = self.hier["shapes"], self.hier["flags"]
        self.nlev = nlev = len(shapes)
        n0 = self.shape[0]
        self.slabs = partition_planes(n0, int(parts), int(lz))
        self.index = [local_planes(n0, s, o, self.halo) for s, o in self.slabs]
        wstart, wwidth = [[0, 0, 0]], [[0, 0, 0]]
        for k in range(1, nlev):
            lev = self.hier["coarse"][k]
            wstart.append([int(v) for v in lev["start"]])
            wwidth.append([int(v) for v in lev["win"].shape[3:]])
        # la (MG2b): levels 1 .. la - 1 distributed like the fine level; their windows cut to each partition
        self.la = int(la)
        # MT: the coarse levels of a whole-level hierarchy (a bounded direction) stored by blocks as
        # Flow3D does (poisson3d Config::ctiled; the same numbers, fewer bytes read); every coarse level is
        # global then (la = 1), the same arrays on every partition
        if coarse not in ("blocks", "whole"):
            raise ValueError(f"coarse must be 'blocks' or 'whole', got {coarse!r}")
        self.store = [None] * nlev
        if coarse == "blocks" and self.hier.get("mode") == "full":
            if self.la != 1:
                raise NotImplementedError("block-stored coarse levels on partitions need la = 1")
            for k in range(1, nlev - 1):
                self.store[k] = block_store(self.hier["coarse"][k], self.dtype, dedup=bool(coarse_dedup))
        cfgs, self.local_windows = [], []
        for (s, o) in self.slabs:
            nloc = o + 2 * self.halo
            lshape = [list(sh) for sh in shapes]
            lshape[0] = [nloc, self.shape[1], self.shape[2]]
            ws, ww, lw = [list(v) for v in wstart], [list(v) for v in wwidth], {}
            for k in range(1, self.la):
                hk, sk, ok = self.halo >> k, s >> k, o >> k
                lshape[k] = [ok + 2 * hk, int(shapes[k][1]), int(shapes[k][2])]
                lw[k] = _local_window(self.hier["coarse"][k], int(shapes[k][0]), sk, ok, hk)
                ws[k], ww[k] = lw[k]["start"], lw[k]["width"]
            self.local_windows.append(lw)
            cfgs.append({"n": [nloc, self.shape[1], self.shape[2]], "h": self.h, "levels": nlev, "lshape": lshape,
                         "coarsen": [[int(f) for f in fl] for fl in flags], "wstart": ws, "wwidth": ww,
                         "mg_f32": int(self.dtype == np.float32), "tol": float(tol), "maxiter": int(maxiter),
                         "tail_level": -1 if tail_level is None else int(tail_level), "lz": int(lz), "graph": 1,
                         "part": 1, "p_own": int(o), "p_start": int(s), "p_halo": self.halo, "p_n0": int(n0),
                         "p_la": self.la})
            if not all(self.periodic):
                cfgs[-1]["periodic"] = [int(p) for p in self.periodic]
            if any(st is not None for st in self.store):
                cfgs[-1]["ctiled"] = 1
                cfgs[-1]["ctile"] = [-1 if st is None else int(st["slots"]) for st in self.store]
        self.cfgs = cfgs

    def uploads(self, i: int):
        """The named arrays of slab ``i``, in the order :class:`PoissonGroup3D` uploads them."""
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(self.dtype))
        idx = self.index[i]
        out = [(f"w{d}", np.ascontiguousarray(self.mu[d][idx])) for d in range(3)]
        for k in range(1, self.nlev - 1):
            lev = self.hier["coarse"][k]
            st = self.store[k]
            if st is not None:  # by blocks (as Flow3D; the whole level, la = 1)
                for key in ("coef", "diag", "live"):
                    arr = st[key] if st[key].size else np.zeros(1, dtype=self.dtype)  # no block stored
                    out.append((f"{key}{k}", np.ascontiguousarray(arr)))
                out.append((f"tslot{k}", np.ascontiguousarray(st["tslot"])))
                out.append((f"uni{k}", np.ascontiguousarray(st["uni"])))
                continue
            if k < self.la:  # a distributed level: the partition's part of the window
                lw = self.local_windows[i][k]
                if lw["win"] is not None:
                    out.append((f"coef{k}", cast(lw["win"].reshape((STENCIL,) + lw["win"].shape[3:]))))
                    out.append((f"diag{k}", cast(lw["diag"])))
                    out.append((f"live{k}", cast(lw["live"])))
            elif lev["win"].size:
                out.append((f"coef{k}", cast(lev["win"].reshape((STENCIL,) + lev["win"].shape[3:]))))
                out.append((f"diag{k}", cast(lev["diag"])))
                out.append((f"live{k}", cast(lev["live"])))
            out.append((f"uni{k}", cast(np.asarray(lev["uni"]).reshape(STENCIL))))
        out.append(("inv", cast(self.hier["inverse"])))
        out.append(("null", cast(self.hier["null"])))
        if self.tail_level is not None:
            tails = self.hier.setdefault("tails", {})
            if int(self.tail_level) not in tails:
                tails[int(self.tail_level)] = tail3d(self.hier, int(self.tail_level))
            out.append(("tail", cast(tails[int(self.tail_level)])))
        return out


class PoissonGroup3D:
    """:class:`Poisson3D` split into ``parts`` slabs along axis 0 and solved as one CG by ``_fluidcraft_poisson3d.Group``
    (every partition on the current GPU, or with ``devices`` one partition
    per GPU; ``la``: distributed coarse levels, MG2b). With the same ``lz`` the result equals
    :class:`Poisson3D`'s bit for bit. All-periodic grids, no
    ``compatible`` for now."""

    def __init__(self, mu, h: float, parts: int, lz: int = 32, mg_dtype=np.float32,
                 tol: float = 1e-10, maxiter: int = 500, mode: str = "window", tail_level=None, hier=None,
                 devices=None, la: int = 1):
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        P = PoissonPartitions3D(mu, h, parts, lz, mg_dtype, tol, maxiter, mode, tail_level, hier, la)
        self.P = P
        self.shape, self.h, self.dtype, self.halo, self.hier = P.shape, P.h, P.dtype, P.halo, P.hier
        self.slabs, self.index, self.la, self.cfgs, self.local_windows = P.slabs, P.index, P.la, P.cfgs, P.local_windows
        # devices: one CUDA device per partition (peer); None: all on the current device (loopback)
        self.devices = [] if devices is None else [int(d) for d in devices]
        self.g = ext.Group(self.cfgs, self.devices)
        for i in range(len(self.slabs)):
            for name, arr in P.uploads(i):
                self.g.set(i, name, arr)
        self.g.prepare()

    def solve(self, rhs):
        """``(x, iterations, relative residual)`` from ``x = 0``; ``x`` assembled from the partitions' own planes."""
        rhs = np.asarray(rhs, dtype=np.float64)
        for i, idx in enumerate(self.index):
            self.g.set(i, "rhs", np.ascontiguousarray(rhs[idx]))
        k = self.g.solve()
        xs = []
        for i, (s, o) in enumerate(self.slabs):
            loc = self.g.get_f64(i, "x", [o + 2 * self.halo, self.shape[1], self.shape[2]])
            xs.append(np.asarray(loc)[:o])
        return np.concatenate(xs, axis=0), int(k), float(self.g.relres())

    def iterations(self) -> list[int]:
        return [int(v) for v in self.g.iterations()]
