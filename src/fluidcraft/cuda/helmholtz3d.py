"""The CUDA solve of ``A x = rhs``, ``A = s - D(mu G .)`` on the live cells (``cuda/poisson3d`` with ``shift = 1``).

The device counterpart of :func:`fluidcraft.ref.helmholtz.make_solver` on an all-periodic 3D grid:
preconditioned CG in float64 with one
V-cycle of :func:`fluidcraft.ref.helmholtz.make_vcycle` (``shift_coarsening="lumped"``), the residual
measured in the norm scaled by the diagonal, the cells without an unknown keeping their start
value.

The system is prepared here exactly as ``make_solver`` prepares it (faces touching a cell
without an unknown dropped, live cells with a zero row taken out), and the hierarchy is built
here by the reference functions (``mg.face_stencil``, ``mg.galerkin``, ``mg.restrict``,
``mg.dense_matrix``, ``mg.generalized_inverse``) in the order of ``make_vcycle``. Each coarse
level is stored whole; its lumped zeroth-order term ``R s`` is added to the centre coefficient
(``make_vcycle`` keeps it as a separate cell term and adds it after the stencil sum, so the two
differ by rounding only), its diagonal is ``centre + R s`` and its live cells are those with a
positive diagonal, as in ``make_vcycle``. The coarsest level is the plain inverse (no deflation:
``null = 0``).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..ref import helmholtz
from ..ref import multigrid as mg
from .poisson3d import CENTRE, STENCIL, extension, level_shapes, unavailable_reason

PERIODIC = (True, True, True)


def prepare_system(mu, shift, live, h: float):
    """``(mu, shift, live)`` as :func:`fluidcraft.ref.helmholtz.make_solver` uses them (float64 numpy)."""
    live = jnp.asarray(live)
    mu = helmholtz._masked_weights(tuple(jnp.asarray(m, dtype=jnp.float64) for m in mu), live)
    shift = jnp.where(live, jnp.asarray(shift, dtype=jnp.float64), 0.0)
    diag = helmholtz.diagonal(mu, shift, live, h)
    live = live & (diag > 0.0)
    mu = helmholtz._masked_weights(mu, live)
    shift = jnp.where(live, shift, 0.0)
    return tuple(np.asarray(m) for m in mu), np.asarray(shift), np.asarray(live)


def hierarchy3d_helmholtz(mu, shift, live, h: float, periodic=PERIODIC) -> dict:
    """The levels of ``helmholtz.make_vcycle`` (lumped) for a prepared system on a 3D grid.

    ``periodic`` gives the periodic directions (default: all; added for H1, the bounded
    directions of a grid with ghost layers). Returns ``shapes``, ``flags``, ``coarse`` (per
    level k >= 1: whole-level ``win`` with the lumped term in the centre, ``cell``, ``diag``,
    ``live``, ``shape``) and ``inverse`` of the coarsest level.
    """
    periodic = tuple(bool(p) for p in periodic)
    shape = tuple(np.shape(mu[0]))
    shapes, flags = level_shapes(shape)
    if len(shapes) < 2:
        raise NotImplementedError("the grid cannot be coarsened once")
    if int(np.prod(shapes[-1])) > mg.DENSE_MAX:
        raise NotImplementedError("the coarsest level is larger than multigrid.DENSE_MAX (the reference would smooth it)")
    coef0 = mg.face_stencil(tuple(jnp.asarray(m) for m in mu), h)
    coef, cell = None, jnp.asarray(shift)
    prev_live = jnp.asarray(live).astype(jnp.float64)
    coarse = [None]
    for k in range(1, len(shapes)):
        fl = flags[k - 1]
        coef = mg.galerkin(coef0 if coef is None else coef, periodic, fl)
        cshape = tuple(coef.shape[3:])
        cell = mg.restrict(prev_live * cell, cshape, periodic, fl)
        diag = mg._centre(coef) + cell
        # M-CL: live above COARSE_LIVE_TAU times the level's largest diagonal;
        # a dropped cell's row, column and lumped term are removed
        alive = diag > mg.COARSE_LIVE_TAU * jnp.max(diag)
        dropped = (diag > 0.0) & jnp.logical_not(alive)
        coef = mg.drop_cells(coef, dropped)
        cell = jnp.where(dropped, 0.0, cell)
        diag = mg._centre(coef) + cell
        win = np.array(coef, dtype=np.float64)
        win[CENTRE] = win[CENTRE] + np.asarray(cell)
        coarse.append({"win": win, "cell": np.asarray(cell), "start": (0, 0, 0), "shape": cshape,
                       "diag": np.asarray(jnp.where(alive, diag, 1.0)), "live": np.asarray(alive, dtype=np.float64),
                       "uni": np.zeros((5, 5, 5))})
        prev_live = alive.astype(jnp.float64)
    dense = mg.dense_matrix(coef) + jnp.diag(cell.ravel())
    inverse = np.asarray(mg.generalized_inverse(dense))
    return {"shapes": shapes, "flags": flags, "coarse": coarse, "inverse": inverse,
            "null": np.zeros(inverse.shape[0]), "periodic": periodic}


def check_bounded(live, periodic) -> None:
    """On a bounded direction the first and the last fine cell must be dead (``fluidcraft/poisson3d/poisson.h``, ``Config::periodic``)."""
    live = np.asarray(live)
    for d, p in enumerate(periodic):
        if p:
            continue
        ends = np.take(live, [0, live.shape[d] - 1], axis=d)
        if np.any(ends):
            raise ValueError(f"direction {d} is bounded but its first or last layer of cells has live cells")


def p3d_config(shape, h: float, hier: dict, mg_dtype, tol: float, maxiter: int, lz: int = 0, graph: int = 1,
               periodic=PERIODIC, store=None, phase=None, recip: bool = False) -> dict:
    """The ``cuda/poisson3d`` configuration of the shift mode for a hierarchy of :func:`hierarchy3d_helmholtz`.

    ``store`` is the list of :func:`coarse_store` (``Config::ctiled`` when some level is stored by
    blocks), ``phase`` the pair of :func:`phase_constants` (``Config::cphase`` when not ``None``),
    ``recip`` the V-cycle's multiplication by stored reciprocals of the diagonals (``Config::recip``).
    """
    shapes, flags = hier["shapes"], hier["flags"]
    nlev = len(shapes)
    cfg = {"n": list(shape), "h": float(h), "levels": nlev,
           "lshape": [list(s) for s in shapes], "coarsen": [[int(f) for f in fl] for fl in flags],
           "wstart": [[0, 0, 0]] * nlev, "wwidth": [[0, 0, 0]] + [list(s) for s in shapes[1:]],
           "mg_f32": int(np.dtype(mg_dtype) == np.float32), "tol": float(tol), "maxiter": int(maxiter),
           "tail_level": -1, "lz": int(lz), "graph": int(graph), "shift": 1,
           "periodic": [int(bool(p)) for p in periodic]}
    # coarse levels by tiles: the same numbers per cell, fewer bytes read
    if store is not None and any(st is not None for st in store):
        cfg["ctiled"] = 1
        cfg["ctile"] = [-1 if st is None else st["slots"] for st in store]
    # the fine tile planes of one phase: constants instead of loads, the same numbers
    if phase is not None and phase[0] is not None:
        cfg.update({"cphase": 1, "pw": phase[0], "pcd": phase[1]})
    # multiply by reciprocals (by tolerance, not bitwise; False keeps the old hashes)
    if recip:
        cfg["recip"] = 1
    return cfg


def coarse_store(hier: dict, mg_dtype, tiles: bool = True) -> list:
    """Per level: :func:`tile_store` of the coarse levels 1 .. n - 2 (``None`` elsewhere, or all ``None`` without ``tiles``)."""
    nlev = len(hier["shapes"])
    store = [None] * nlev
    if tiles:
        for k in range(1, nlev - 1):
            lev = hier["coarse"][k]
            store[k] = tile_store(lev["win"], lev["diag"], lev["live"], np.dtype(mg_dtype))
    return store


def upload(setter, mu, shift, live, h: float, hier: dict, mg_dtype, store=None) -> None:
    """The buffers of the shift mode (weights, ``cdiag``, ``cdiag64``, ``sdead``, coarse levels, inverse).

    ``setter(name, array)`` is ``Solver.set`` of ``_fluidcraft_poisson3d`` or the poisson3d setter of
    ``_fluidcraft_heat3d``; ``store`` the list of :func:`coarse_store` used for :func:`p3d_config`.
    """
    dtype = np.dtype(mg_dtype)
    cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(dtype))
    for d in range(3):
        setter(f"w{d}", np.ascontiguousarray(mu[d], dtype=np.float64))
    scaled = h * h * shift
    setter("cdiag", cast(scaled))
    setter("cdiag64", np.ascontiguousarray(scaled, dtype=np.float64))
    setter("sdead", np.ascontiguousarray(~np.asarray(live, dtype=bool), dtype=np.uint8))
    nlev = len(hier["shapes"])
    for k in range(1, nlev - 1):
        lev = hier["coarse"][k]
        st = None if store is None else store[k]
        if st is not None:
            for key in ("coef", "diag", "live", "tslot"):
                arr = st[key] if st[key].size else np.zeros(1, dtype=st[key].dtype)  # no block stored
                setter(f"{key}{k}", np.ascontiguousarray(arr))
            setter(f"uni{k}", np.ascontiguousarray(st["uni"]))
            continue
        setter(f"coef{k}", cast(lev["win"].reshape((STENCIL,) + lev["win"].shape[3:])))
        setter(f"diag{k}", cast(lev["diag"]))
        setter(f"live{k}", cast(lev["live"]))
        setter(f"uni{k}", cast(np.asarray(lev["uni"]).reshape(STENCIL)))
    setter("inv", cast(hier["inverse"]))
    setter("null", cast(hier["null"]))


TILE = (2, 4, 8)    # the storage blocks of Config::ctiled (cuda/poisson3d/src/coarse.cuh, locate, kBlockCells)
BLOCK = 2 * 4 * 8


def tile_store(win, diag, live, dtype):
    """A coarse level stored by blocks of 2 x 4 x 8 cells (``Config::ctiled``) in the cycle precision ``dtype``.

    ``uni`` is the most frequent 125-point stencil among the cells (1, 2, 4) of the blocks; a block whose
    every cell has exactly these coefficients, diagonal ``uni[centre]`` and live 1 (compared in ``dtype``)
    is marked -1 and not stored; every other block gets a slot of 64 cells in block order. Returns
    ``{"uni", "tslot", "coef", "diag", "live", "slots"}``, or ``None`` when the level does not divide
    into blocks.
    """
    shape = tuple(win.shape[3:])
    if any(n % t for n, t in zip(shape, TILE)):
        return None
    w = np.asarray(win, dtype=np.float64).astype(dtype).reshape((STENCIL,) + shape)
    dg = np.asarray(diag, dtype=np.float64).astype(dtype)
    lv = np.asarray(live, dtype=np.float64).astype(dtype)
    firsts = np.ascontiguousarray(w[:, 1::TILE[0], 2::TILE[1], 4::TILE[2]].reshape(STENCIL, -1).T)
    keys, counts = np.unique(firsts.view(np.dtype((np.void, firsts.dtype.itemsize * STENCIL))).ravel(),
                             return_counts=True)
    uni = np.frombuffer(keys[np.argmax(counts)].tobytes(), dtype=dtype).copy()
    same = np.ones(shape, dtype=bool)
    for o in range(STENCIL):
        same &= w[o] == uni[o]
    same &= (dg == uni[STENCIL // 2]) & (lv == dtype.type(1))
    nt = tuple(n // t for n, t in zip(shape, TILE))
    tiled = lambda a: a.reshape(a.shape[:-3] + (nt[0], TILE[0], nt[1], TILE[1], nt[2], TILE[2]))
    uniform = tiled(same).all(axis=(1, 3, 5)).ravel()
    stored = np.flatnonzero(~uniform)
    tslot = np.full(uniform.size, -1, dtype=np.int32)
    tslot[stored] = np.arange(stored.size, dtype=np.int32)

    def pack(a):  # [..., cells] -> [..., stored blocks * 64] in block order, cells of a block row-major
        t = tiled(a)
        t = np.moveaxis(t, (-6, -4, -2, -5, -3, -1), (-6, -5, -4, -3, -2, -1)).reshape(a.shape[:-3] + (-1, BLOCK))
        return np.ascontiguousarray(t[..., stored, :].reshape(a.shape[:-3] + (-1,)))

    return {"uni": uni, "tslot": tslot, "coef": pack(w), "diag": pack(dg), "live": pack(lv),
            "slots": int(stored.size)}


def phase_constants(mu, scaled, live):
    """``(pw, pcd)``: the most frequent weight of the live cells and the most frequent ``h^2 s`` among them.

    ``(None, None)`` without live cells. The device marks the tile planes where every cell has these
    (``Config::cphase``, ``fine::prep_phase``); the choice only decides where the constants are used.
    """
    live = np.asarray(live, dtype=bool)
    w = np.asarray(mu[0], dtype=np.float64)[live]
    if w.size == 0:
        return None, None
    vals, counts = np.unique(w, return_counts=True)
    pw = float(vals[np.argmax(counts)])
    cd = np.asarray(scaled, dtype=np.float64)[live][w == pw]
    vals, counts = np.unique(cd, return_counts=True)
    return pw, float(vals[np.argmax(counts)])


class Helmholtz3D:
    """``solve(rhs, x0) -> (x, iterations, relative residual)`` for ``(s - D(mu G .)) x = rhs`` on ``live``.

    ``mu`` are the face weights (any faces; those touching a cell without an unknown are dropped
    here), ``shift`` the cell coefficient ``s >= 0``, ``live`` the cells with an unknown; ``periodic``
    gives the periodic directions (default all; a bounded direction needs dead first and last cells). ``mg_dtype`` is the V-cycle precision (float32: flexible CG, as the
    pressure solver). Cells that are not live keep their ``x0``. ``hier`` reuses a hierarchy built
    by :func:`hierarchy3d_helmholtz` for the same system. The coarse levels are stored by tiles
    (:func:`tile_store`) and the fine tile planes of the most frequent phase are marked (:func:`phase_constants`).
    ``recip`` (default) multiplies by stored reciprocals of the diagonals in the V-cycle; ``False`` divides by the
    diagonals, the arithmetic of the earlier hashes and of :class:`fluidcraft.cuda.heat3d.Heat3D`'s solves.
    """

    def __init__(self, mu, shift, live, h: float, mg_dtype=np.float64, tol: float = 1e-10, maxiter: int = 200,
                 lz: int = 0, graph: int = 1, hier=None, periodic=PERIODIC, recip: bool = True):
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        if len(mu) != 3:
            raise NotImplementedError("the CUDA solver is 3D")
        self.h = float(h)
        self.periodic = tuple(bool(p) for p in periodic)
        self.mu, self.shift, self.live = prepare_system(mu, shift, live, self.h)
        check_bounded(self.live, self.periodic)
        self.shape = tuple(self.mu[0].shape)
        self.dtype = np.dtype(mg_dtype)
        self.hier = hier if hier is not None else hierarchy3d_helmholtz(self.mu, self.shift, self.live, self.h,
                                                                        self.periodic)
        self.store = coarse_store(self.hier, self.dtype)
        ph = phase_constants(self.mu, self.h * self.h * self.shift, self.live)
        cfg = p3d_config(self.shape, self.h, self.hier, self.dtype, tol, maxiter, lz, graph, self.periodic,
                         self.store, ph, recip)
        self.cfg = cfg
        self.s = ext.Solver(cfg)
        upload(self.s.set, self.mu, self.shift, self.live, self.h, self.hier, self.dtype, self.store)
        self.s.prepare()

    @property
    def cells(self) -> int:
        return int(np.prod(self.shape))

    def solve(self, rhs, x0=None):
        """``(x, iterations, relative residual)``; the residual in the norm scaled by the diagonal."""
        start = np.zeros(self.shape) if x0 is None else np.asarray(x0, dtype=np.float64)
        self.s.set("rhs", np.ascontiguousarray(np.where(self.live, rhs, 0.0), dtype=np.float64))
        self.s.set("x", np.ascontiguousarray(start, dtype=np.float64))
        k = self.s.solve()
        x = self.s.get_f64("x", list(self.shape))
        return x, int(k), float(self.s.relres())

    def describe(self) -> str:
        return self.s.describe()

