"""Python side of the whole CUDA step: buffers from the reference layer, driving, results.

Two step formulations, both from the reference layer:

* ``bc`` given (a bounded grid): :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`
  with ``immerse=bdim.mix``, no closure, corrector ``"once"``; Poisson weights
  :func:`fluidcraft.ref.boundary.poisson_weights`; the momentum-exchange sums of
  :mod:`fluidcraft.cases.flows.turek_hron_cfd_2d` and :mod:`fluidcraft.cases.flows.schaefer_turek_2d`.
* ``bc=None`` (every direction periodic): :func:`fluidcraft.ref.stepper.make_immersed_step`
  with the same slots; Poisson weights ``imm.mu0``.

The preconditioner is :func:`fluidcraft.ref.multigrid.make_vcycle` (float64) or its
single-precision copy (``mg_dtype=float32``, flexible CG as with
:func:`fluidcraft.ref.multigrid.make_vcycle_single`); its hierarchy is built here by the
reference functions and uploaded once.
"""

from __future__ import annotations

import functools
import importlib
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import _backend
from ..ref import multigrid as mg
from ..ref import ops
from ..ref.boundary import _check, _side_velocity, boundary_faces, make_fill, poisson_weights
from ..ref.grid import Grid
from ..ref.poisson import dead_cells
from .schemes import scheme_code, scheme_name

KIND = {"wall": 1, "slip": 2, "inflow": 3, "outflow": 4}
TAIL_MAX = 2048    # largest level folded into the precomputed coarse correction

DEFAULT_OPTIONS = {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 0, "pdl": 0, "cluster": 0, "uniform": 0,
                   "tiles": 0}


@functools.cache
def extension():
    """The module ``_fluidcraft_step2d``, or ``None`` when it is not built."""
    if _backend.reference_forced():
        return None
    try:
        return importlib.import_module("_fluidcraft_step2d")
    except ImportError:
        return None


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
        return "the CUDA extension _fluidcraft_step2d is not built (cmake -S cuda -B build)"
    return "no CUDA device"


# --------------------------------------------------------------------------- hierarchy

def hierarchy(mu, h: float, periodic) -> dict:
    """The levels of :func:`fluidcraft.ref.multigrid.make_vcycle`, built by the same functions.

    Returns the per-level shapes, coarsening flags, coefficients (levels >= 1),
    diagonals and live masks, and the deflated inverse of the coarsest level.
    """
    ndim = len(mu)
    periodic = tuple(bool(p) for p in periodic)
    dead = dead_cells(mu)
    c = 2.0 * ndim / (h * h)
    diag0 = sum(m + jnp.roll(m, -1, axis=d) for d, m in enumerate(mu)) / (h * h)
    levels = [{"shape": tuple(mu[0].shape), "diag": jnp.where(dead, c, diag0),
               "live": jnp.logical_not(dead)}]
    coef = None
    while True:
        flags = mg._coarsen_flags(levels[-1]["shape"])
        if not any(flags):
            break
        coef = mg.galerkin(mg.face_stencil(mu, h) if coef is None else coef, periodic, flags)
        levels[-1]["coarsen"] = flags
        diag = mg._centre(coef)
        live = diag > 0.0
        levels.append({"shape": tuple(coef.shape[ndim:]), "coef": coef,
                       "diag": jnp.where(live, diag, 1.0), "live": live})
    if len(levels) < 2:
        raise NotImplementedError("the grid cannot be coarsened once; the 2D step needs two levels")
    last = levels[-1]
    last["coarsen"] = (False,) * ndim
    size = int(np.prod(last["shape"]))
    if size > mg.DENSE_MAX:
        raise NotImplementedError(f"coarsest level of {size} cells (dense limit {mg.DENSE_MAX})")
    dense = mg.dense_matrix(last["coef"])
    inverse, null = mg.deflated_inverse(dense, last["live"].astype(mu[0].dtype).ravel())
    return {"levels": levels, "inverse": inverse, "null": null, "dead": dead, "c": c,
            "periodic": periodic}


def tail_matrix(hier: dict, start: int, sweeps: int = 2) -> np.ndarray:
    """The V-cycle of levels ``start`` and below as a dense matrix (it is linear in its input).

    Column ``j`` is the cycle of :func:`fluidcraft.ref.multigrid.make_vcycle` applied at
    level ``start`` to the unit vector ``e_j``, computed with the reference functions
    in float64; the device applies it as one matrix-vector product.
    """
    levels, periodic = hier["levels"], hier["periodic"]
    last = len(levels) - 1
    if not 0 < start < last:
        raise ValueError(f"tail level must lie strictly between 0 and {last}")
    dtype = levels[start]["coef"].dtype

    def smooth(k, g, x, order):
        lev = levels[k]
        red, black = mg._colours(lev["shape"], dtype)
        colours = {"red": red, "black": black}
        live = lev["live"].astype(dtype)
        for colour in order:
            x = x + colours[colour] * live * (g - mg.apply_stencil(lev["coef"], x)) / lev["diag"]
        return x

    def cycle(k, g):
        lev = levels[k]
        if k == last:
            return mg.dense_solve(hier["inverse"], g, hier["null"])
        live = lev["live"].astype(dtype)
        x = jnp.zeros_like(g)
        for _ in range(sweeps):
            x = smooth(k, g, x, ("red", "black"))
        r = live * (g - mg.apply_stencil(lev["coef"], x))
        e = cycle(k + 1, mg.restrict(r, levels[k + 1]["shape"], periodic, lev["coarsen"]))
        x = x + live * mg.prolong(e, periodic, lev["coarsen"])
        for _ in range(sweeps):
            x = smooth(k, g, x, ("black", "red"))
        return x

    shape = levels[start]["shape"]
    size = int(np.prod(shape))
    eye = jnp.eye(size, dtype=dtype).reshape((size,) + shape)
    cols = jax.jit(jax.vmap(lambda g: cycle(start, g).ravel()))(eye)
    return np.asarray(cols).T.copy()


def uniform_stencil(coef: np.ndarray):
    """The most common 25-coefficient stencil of a level (rows of ``coef``) and the cells holding it bitwise.

    Away from the body and the domain boundary a Galerkin level holds one stencil,
    computed from identical inputs by identical arithmetic; the kernels apply it
    from registers there and read the stored coefficients elsewhere, which gives the
    same bits.
    """
    bits = coef.view(np.uint32 if coef.dtype == np.float32 else np.uint64)
    rows, counts = np.unique(bits, axis=0, return_counts=True)
    mode = rows[np.argmax(counts)]
    flags = np.all(bits == mode[None, :], axis=1)
    return mode.view(coef.dtype).copy(), flags.astype(np.uint8)


def default_tail_level(hier: dict, tail_max: int = TAIL_MAX) -> int:
    """The first level with at most ``tail_max`` cells, if it is not the coarsest."""
    levels = hier["levels"]
    for k in range(1, len(levels) - 1):
        if int(np.prod(levels[k]["shape"])) <= tail_max:
            return k
    return -1


# --------------------------------------------------------------------------- solver

class Flow2D:
    """The CUDA step for one grid, one immersion and ``envs`` environments.

    ``bc`` is the boundary specification of :mod:`fluidcraft.ref.boundary` for a
    bounded grid, or ``None`` for an all-periodic one. ``own`` is
    ``(own_f, own_c)`` of the momentum exchange (B10, B2: faces and cells within a
    margin of the body), or ``None`` (no force sums). ``mg_dtype`` is the precision
    of the V-cycle; the CG and the state are float64. ``options`` switches the
    measured tricks (cuda/step2d/src/step.h, Options); ``tail_level`` picks the first
    level of the precomputed coarse correction (``"auto"``: :func:`default_tail_level`).

    ``convection``: this step has the central scheme only (its fused and tiled kernels read
    five-point patterns), and the scheme has to be named: ``convection="central"``. Without a name
    the default scheme applies, which this step cannot run, and the constructor raises.

    Batched environments share the grid, the immersion weights, the boundary data and ``dt``.
    ``env_nu=True`` gives each environment its own viscosity (:meth:`set_nu`; all start at ``nu``).
    ``actuation`` (a tuple of face fields ``m``, one per direction) gives each environment the body
    velocity ``a_e m`` (:meth:`set_actuation`; all amplitudes start at zero); ``imm.body`` must then
    be zero. ``env_bc=True`` gives each environment its own boundary data (:meth:`set_boundary`: side
    velocities, outflow speeds; the kinds of the sides stay those of ``bc``; all start at ``bc``).
    With any of them, every environment takes the arithmetic of a solver of one environment built
    with its viscosity, its boundary conditions and with ``imm.body = a_e m``.
    """

    def __init__(self, grid: Grid, imm, nu: float, dt: float, bc=None, tol: float = 1e-10,
                 maxiter: int = 500, mg_dtype=np.float64, envs: int = 1, own=None, options=None,
                 tail_level="auto", sweeps: int = 2, convection=None, env_nu: bool = False,
                 actuation=None, env_bc: bool = False):
        if scheme_name(convection) != "central":
            raise NotImplementedError(
                f"the 2D fixed-body device step has the central convection only, got "
                f"{scheme_name(convection)!r}: pass convection='central'")
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        if grid.ndim != 2:
            raise NotImplementedError("the 2D step is 2D")
        self.grid, self.nu, self.dt, self.envs = grid, float(nu), float(dt), int(envs)
        self.bounded = bc is not None
        if self.bounded:
            bc = _check(grid, bc)
        elif not all(grid.periodic):
            raise ValueError("a grid with bounded directions needs bc")
        self.bc = bc
        self.mg_dtype = np.dtype(mg_dtype)
        opts = dict(DEFAULT_OPTIONS)
        opts.update({k: v for k, v in (options or {}).items() if k in DEFAULT_OPTIONS})
        self.options = opts
        h = grid.h
        mu = poisson_weights(imm, grid) if self.bounded else tuple(imm.mu0)
        self.mu = mu
        hier = hierarchy(mu, h, grid.periodic)
        self.hier = hier
        levels = hier["levels"]
        if isinstance(tail_level, tuple) and tail_level[0] == "auto":
            tail_level = default_tail_level(hier, tail_level[1])
        elif tail_level == "auto":
            tail_level = default_tail_level(hier)
        self.tail_level = int(tail_level) if tail_level is not None else -1
        kind = [[0, 0], [0, 0]]
        speed = [[0.0, 0.0], [0.0, 0.0]]
        if self.bounded:
            for d, sides in enumerate(bc):
                if sides is None:
                    continue
                for s, side in enumerate(sides):
                    kind[d][s] = KIND[side.kind]
                    speed[d][s] = float(side.speed or 0.0)
        config = {
            "ndim": 2, "n": list(grid.shape), "ghost": list(grid.ghost),
            "periodic": [int(p) for p in grid.periodic], "envs": self.envs,
            "h": float(h), "nu": self.nu, "dt": self.dt, "tol": float(tol), "maxiter": int(maxiter),
            "bounded": int(self.bounded), "kind": kind, "speed": speed, "scheme": scheme_code("central"),
            "has_sigma": int(bool(np.any(np.asarray(imm.sigma) != 0.0))),
            "forces": int(own is not None),
            "levels": len(levels), "lshape": [list(lev["shape"]) for lev in levels],
            "coarsen": [[int(f) for f in lev["coarsen"]] for lev in levels],
            "mg_f32": int(self.mg_dtype == np.float32), "sweeps": int(sweeps),
            "tail_level": self.tail_level, "options": opts,
            "env_nu": int(bool(env_nu)), "env_body": int(actuation is not None),
            "env_bc": int(bool(env_bc)),
        }
        if env_bc and not self.bounded:
            raise ValueError("env_bc needs a bounded grid")
        self.env_bc = bool(env_bc)
        self.env_nu = bool(env_nu)
        self.actuated = actuation is not None
        if self.actuated and any(np.any(np.asarray(b) != 0.0) for b in imm.body):
            raise ValueError("with actuation the body velocity is a_e m: imm.body must be zero")
        self.config = config
        self._s = ext.Flow(config)
        self._upload_geometry(imm, mu, own)
        self._upload_hierarchy(hier)
        if self.tail_level > 0 and opts.get("tail"):
            tail = tail_matrix(hier, self.tail_level, sweeps)
            self._s.set("mg_tail", np.ascontiguousarray(tail, dtype=self.mg_dtype))
        if self.env_nu:
            self.set_nu(np.full(self.envs, self.nu))
        if self.actuated:
            for d in range(grid.ndim):
                self._set(f"body_mode_{d}", np.broadcast_to(np.asarray(actuation[d], dtype=np.float64),
                                                            tuple(grid.shape)))
            self.set_actuation(np.zeros(self.envs))

    # ------------------------------------------------------------------ uploads

    def _set(self, name, a, dtype=np.float64):
        self._s.set(name, np.ascontiguousarray(np.asarray(a), dtype=dtype))

    def _upload_geometry(self, imm, mu, own):
        grid = self.grid
        h = grid.h
        n = grid.ndim
        for d in range(n):
            self._set(f"mu0_{d}", imm.mu0[d])
            if not self.actuated:          # with actuation the device writes body_d from the amplitudes
                self._set(f"body_{d}", imm.body[d])
            for e in range(n):
                self._set(f"mu1n_{d}{e}", imm.mu1n[d][e])
            band = (np.asarray(imm.mu0[d]) != 1.0)
            for e in range(n):
                band = band | (np.asarray(imm.mu1n[d][e]) != 0.0)
            self._set(f"band_{d}", band, np.uint8)
            self._set(f"w_{d}", mu[d])
        dead = np.asarray(dead_cells(mu))
        self._set("live", ~dead)
        self._set("dead", dead, np.uint8)
        ones = np.ones_like(dead)
        for d in range(n):
            w = np.asarray(mu[d])
            ones = ones & (w == 1.0) & (np.roll(w, -1, axis=d) == 1.0)
        self._set("cls", dead.astype(np.uint8) | (ones.astype(np.uint8) << 1), np.uint8)
        if self.config["has_sigma"]:
            self._set("sigma", imm.sigma)
        if self.bounded:
            self._check_band(imm)
            self._upload_boundary([self.bc] * (self.envs if self.env_bc else 1))
        if own is not None:
            own_f, own_c = own
            for j in range(n):
                self._set(f"fw_{j}", own_f[j])
                flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(n))
                self._set(f"pd_{j}", ops.divergence(flux, h))
            self._set("oc", own_c)

    def _lines(self, bc) -> dict:
        """``{name: line}`` of the prescribed side velocities of ``bc`` (walls and inflows with a velocity)."""
        grid = self.grid
        out = {}
        for d, sides in enumerate(bc):
            if sides is None:
                continue
            for s, side in enumerate(sides):
                if side.kind not in ("wall", "inflow") or side.velocity is None:
                    continue
                for comp in range(grid.ndim):
                    full = _side_velocity(grid, side, d, s, comp)
                    out[f"bc_{d}_{s}_{comp}"] = full[0, :] if d == 0 else full[:, 0]
        return out

    def _upload_boundary(self, bcs):
        """Side lines, constant fluxes (and, with env_bc, outflow speeds) of one bc, or of one per environment."""
        lines = [self._lines(bc) for bc in bcs]
        if any(set(x) != set(lines[0]) for x in lines):
            raise ValueError("every environment needs velocities on the same sides")
        for name in lines[0]:
            self._set(name, np.stack([x[name] for x in lines]) if self.env_bc else lines[0][name])
        flux = np.stack([self._constant_fluxes(bc) for bc in bcs])
        self._set("bc_flux", flux if self.env_bc else flux[0])
        if self.env_bc:
            speed = np.zeros((len(bcs), 4))
            for e, bc in enumerate(bcs):
                for d, sides in enumerate(bc):
                    if sides is None:
                        continue
                    for s, side in enumerate(sides):
                        speed[e, 2 * d + s] = float(side.speed or 0.0)
            self._set("bc_speed", speed)

    def set_boundary(self, bcs):
        """The boundary conditions of every environment (needs ``env_bc=True``): a sequence of E specifications
        of :mod:`fluidcraft.ref.boundary` with the kinds of the solver's ``bc``; their velocities and outflow
        speeds may differ."""
        if not self.env_bc:
            raise RuntimeError("this solver has one set of boundary conditions for all environments (env_bc=False)")
        bcs = [_check(self.grid, bc) for bc in bcs]
        if len(bcs) != self.envs:
            raise ValueError(f"need {self.envs} boundary specifications, got {len(bcs)}")
        kinds = [[None if s is None else tuple(x.kind for x in s) for s in bc] for bc in bcs]
        ref = [None if s is None else tuple(x.kind for x in s) for s in self.bc]
        if any(k != ref for k in kinds):
            raise ValueError("the kinds of the sides must be those of the solver's bc")
        self._upload_boundary(bcs)

    def _constant_fluxes(self, bc=None):
        """``(sign h) S`` of :func:`fluidcraft.ref.boundary.net_outflux` for every side but the outflows.

        The boundary faces of a wall, slip or inflow side hold the values ``fill`` sets
        (the mixing does not reach them), the same in every stage; index ``2 d + s``.
        """
        grid = self.grid
        bc = self.bc if bc is None else bc
        fill = make_fill(grid, bc)
        filled = fill(tuple(jnp.zeros(grid.shape) for _ in range(grid.ndim)))
        area = grid.h ** (grid.ndim - 1)
        out = np.zeros(4)
        for d, s, mask in boundary_faces(grid):
            if bc[d][s].kind == "outflow":
                continue
            sign = 1.0 if s else -1.0
            out[2 * d + s] = float(sign * area * ops.fixed_sum(jnp.where(jnp.asarray(mask), filled[d], 0.0)))
        return out

    def _check_band(self, imm):
        """The mixing must not read ghost or boundary values (the device mixes interior faces only)."""
        grid = self.grid
        shape = grid.shape
        for c in range(grid.ndim):
            touched = np.zeros(shape, dtype=bool)
            for d in range(grid.ndim):
                if grid.periodic[d]:
                    continue
                k = grid._index(d)
                g, nc = grid.ghost[d], grid.cells[d]
                outside = (k <= g) | (k >= g + nc) if c == d else (k < g) | (k >= g + nc)
                touched = touched | np.broadcast_to(outside, shape)
            band = (np.asarray(imm.mu0[c]) != 1.0)
            for e in range(grid.ndim):
                band = band | (np.asarray(imm.mu1n[c][e]) != 0.0)
            reach = band.copy()
            for d in range(grid.ndim):
                reach = reach | np.roll(band, 1, axis=d) | np.roll(band, -1, axis=d)
            if np.any(reach & touched):
                raise NotImplementedError("the immersed band reaches the domain boundary")

    def _upload_hierarchy(self, hier):
        T = self.mg_dtype
        levels = hier["levels"]
        mu = self.mu
        self._set("mg_w0", mu[0], T)
        self._set("mg_w1", mu[1], T)
        self._set("mg_diag0", levels[0]["diag"], T)
        self._set("mg_live0", levels[0]["live"], T)
        for k in range(1, len(levels)):
            lev = levels[k]
            coef = np.asarray(lev["coef"]).reshape((25,) + lev["shape"])
            self._set(f"mg_coef{k}", coef, T)
            self._set(f"mg_diag{k}", lev["diag"], T)
            self._set(f"mg_live{k}", lev["live"], T)
        self._set("mg_inv", hier["inverse"], T)
        self._set("mg_null", hier["null"], T)
        self.uniform_fraction = {}
        names = set(self._s.names())
        for k in range(1, len(levels)):
            if f"mg_uni{k}" not in names:
                continue
            coef = np.ascontiguousarray(np.asarray(levels[k]["coef"]).reshape(25, -1).T, dtype=T)
            stencil, flags = uniform_stencil(coef)
            self._set(f"mg_ust{k}", stencil, T)
            self._set(f"mg_uni{k}", flags.reshape(levels[k]["shape"]), np.uint8)
            self.uniform_fraction[k] = float(flags.mean())

    # ------------------------------------------------------------------ state

    def _env_shape(self):
        return [self.envs] + list(self.grid.shape)

    def set_state(self, u, phi=None):
        """``u``: tuple of components, each (E, *shape) or (*shape) (filled, as the reference's state)."""
        for d in range(self.grid.ndim):
            a = np.broadcast_to(np.asarray(u[d], dtype=np.float64), tuple(self._env_shape()))
            self._set(f"u{d}", a)
        if phi is None:
            phi = np.zeros(self._env_shape())
        self._set("phi", np.broadcast_to(np.asarray(phi, dtype=np.float64), tuple(self._env_shape())))

    def fill_state(self):
        """``fill(u)`` of the state in place, with every environment's boundary data (the device's fill of every
        step; bounded grids). The fused stage kernels read the state as filled: a state that holds the boundary
        values of other boundary conditions is filled before the first step."""
        self._s.fill_state()

    def state(self):
        shape = self._env_shape()
        u = tuple(self._s.get_f64(f"u{d}", shape) for d in range(self.grid.ndim))
        phi = self._s.get_f64("phi", shape)
        return u, phi

    def set_nu(self, nu):
        """The viscosity of every environment, shape (E,) or a scalar (needs ``env_nu=True``)."""
        if not self.env_nu:
            raise RuntimeError("this solver has one viscosity for all environments (env_nu=False)")
        self._set("nu_env", np.broadcast_to(np.asarray(nu, dtype=np.float64), (self.envs,)))

    def set_actuation(self, amplitude):
        """The actuation amplitude ``a_e`` of every environment, shape (E,) or a scalar: the body
        velocity becomes ``a_e m`` (needs ``actuation``). The device writes the fields at once."""
        if not self.actuated:
            raise RuntimeError("this solver has no actuation field")
        self._set("body_amp", np.broadcast_to(np.asarray(amplitude, dtype=np.float64), (self.envs,)))

    # ------------------------------------------------------------------ stepping

    def advance(self, nsteps: int):
        self._s.advance(int(nsteps))

    def synchronize(self):
        self._s.synchronize()

    def time_steps(self, nsteps: int) -> float:
        """Seconds per step over ``nsteps`` steps (after one warm-up step)."""
        return self._s.time_steps(int(nsteps))

    def history(self):
        """``(sums, iterations)``: (steps, E, 8) momentum-exchange sums and (steps, E, 2) CG iterations."""
        sums, iters = self._s.history(self.envs)
        return np.asarray(sums), np.asarray(iters)

    def clear_history(self):
        self._s.clear_history()

    def forces(self, rho: float = 1.0) -> np.ndarray:
        """Force on the body per step, (steps, E, 2): ``-rho q / dt`` with ``q = Q1 / 2 + Q2`` (B10, B2)."""
        sums, _ = self.history()
        vol = self.grid.h ** self.grid.ndim
        imp1 = vol * sums[..., 0:2] + vol * sums[..., 2:4]
        imp2 = vol * sums[..., 4:6] + vol * sums[..., 6:8]
        q = 0.5 * imp1 + imp2
        return -rho * q / self.dt

    def profile(self, nsteps: int):
        """``[(kernel, launches, milliseconds)]`` of the fused path over ``nsteps`` steps (no graph)."""
        return [tuple(t) for t in self._s.profile(int(nsteps))]

    def kernel_bench(self, reps: int = 50):
        """``[(kernel, reps, microseconds per launch)]`` for one fused step, each launch replayed
        ``reps`` times in a CUDA graph. Leaves the work buffers and the state overwritten."""
        return [tuple(t) for t in self._s.kernel_bench(int(reps))]

    def describe(self) -> str:
        return self._s.describe()


# --------------------------------------------------------------------------- moving-body step (K3)

MOVING_KINDS = {"lateral": 1, "curvature": 2, "circle": 3}

INFLUENCE_PRESETS = {
    "stage1_1": {"stage1": 1, "stage2": 0, "cycles": 0, "warm": True, "initial": "solve", "predict": False, "extrap": False},
    "stage1_10_predict": {"stage1": 10, "stage2": 0, "cycles": 0, "warm": True, "initial": "solve", "predict": True, "extrap": False},
    "vcycle_1_predict": {"stage1": 0, "stage2": 0, "cycles": 1, "warm": True, "initial": "solve", "predict": True, "extrap": False},
    "stage2_10_vcycle_1_predict": {"stage1": 0, "stage2": 10, "cycles": 1, "warm": True, "initial": "solve", "predict": True, "extrap": False},
}


def _parse_influence(influence):
    if influence is None:
        return {"inf_active": 0, "inf_stage1": 1, "inf_stage2": 1, "inf_cycles": 0,
                "inf_warm": 1, "inf_initial_solve": 1, "inf_predict": 0, "inf_extrap": 0}
    if influence not in INFLUENCE_PRESETS:
        raise ValueError(f"unknown influence policy {influence!r}")
    d = INFLUENCE_PRESETS[influence]
    return {"inf_active": 1, "inf_stage1": int(d["stage1"]), "inf_stage2": int(d["stage2"]),
            "inf_cycles": int(d["cycles"]), "inf_warm": int(bool(d["warm"])),
            "inf_initial_solve": int(d["initial"] == "solve"),
            "inf_predict": int(bool(d["predict"])), "inf_extrap": int(bool(d["extrap"]))}


class MovingBody2D:
    """Whole CUDA step for a self-propelled swimmer (B5, B16) or moving rigid circle (B14).

    Combines ``fluidcraft_body2d`` (device kinematics, window SDF/BDIM geometry, weak-link pinning,
    momentum-free deformation correction, influence right-hand sides, and device 3x3 Schur
    solve) with ``_fluidcraft_step2d`` (fused stage mixing, dynamic window Galerkin multigrid
    hierarchy update, preconditioned CG / R2 influence reuse, and CUDA Graph capture).
    """

    def __init__(self, grid: Grid, nu: float, dt: float, *, kind: str = "lateral",
                 swimmer=None, gait=None, radius: float = 0.5, walls=None,
                 density_ratio: float = 1.0, force=(0.0, 0.0, 0.0), eps_cells: float = 1.0,
                 weak_link: float | None = None, sigma: bool = True,
                 margin_cells: int = 8, window=None, tol: float = 1e-10,
                 tol_influence: float | None = None,
                 maxiter: int = 500, mg_dtype=np.float64, envs: int = 1, options=None,
                 sweeps: int = 2, warm_pressure: bool = False, warm_inf: bool = False,
                 influence=None, times=None, fringe=None, convection=None):
        ext = extension()
        if ext is None:
            raise RuntimeError(unavailable_reason())
        if grid.ndim != 2 or not all(grid.periodic):
            raise NotImplementedError("MovingBody2D supports 2D periodic grids")
        if kind not in MOVING_KINDS:
            raise ValueError(f"kind must be one of {tuple(MOVING_KINDS)}, got {kind!r}")
        from ..ref import swimmer2d as ref_body
        from .body2d import LateralGait2D, CurvatureGait2D, window_shape

        self.grid, self.nu, self.dt, self.envs = grid, float(nu), float(dt), int(envs)
        self.kind = kind
        self.deforming = kind in ("lateral", "curvature")
        self.mg_dtype = np.dtype(mg_dtype)
        h = float(grid.h)
        eps = float(eps_cells) * h
        if weak_link is None:
            weak_link = 1e-6 if self.deforming else 0.0
        self.eps = eps
        self.weak_link = float(weak_link)
        self.sigma = bool(sigma) if self.deforming else False
        self.density_ratio = float(density_ratio)
        self.force = tuple(float(v) for v in force)
        self.influence_spec = _parse_influence(influence)

        if self.deforming:
            if gait is None:
                gait = LateralGait2D() if kind == "lateral" else CurvatureGait2D()
            self.gait = gait
            if swimmer is None:
                if kind == "lateral":
                    from fluidcraft.geometry import swimmers2d
                    # the reference swimmer of the device gait: x = s unless the gait is the inextensible one
                    swimmer = swimmers2d.eel(h, "inextensible" if getattr(gait, "inextensible", False) else "type10")
                else:
                    from fluidcraft.geometry import swimmers2d
                    swimmer = swimmers2d.fish(h)
            self.swimmer = swimmer
            if window is None:
                if times is None:
                    times = np.linspace(0.0, 2.0, 65)
                rad = ref_body.swimmer_radius(swimmer, times)
                window = window_shape(grid, rad, eps, margin_cells)
            self.window = (int(window[0]), int(window[1]))
            self.npoints = int(swimmer.s.size)
            i0 = 1 if swimmer.head_tip else 0
            i1 = self.npoints - 1 if swimmer.tail_tip else self.npoints
            self.nvert = int(swimmer.head_tip) + int(swimmer.tail_tip) + 2 * (i1 - i0)
            self.link_sweeps = 4 * int(math.ceil(eps_cells)) + 2
            self.has_walls = False
            self.walls_arrays = None
        else:
            self.swimmer = None
            self.gait = None
            self.radius = float(radius)
            if window is None:
                window = window_shape(grid, self.radius, eps, margin_cells)
            self.window = (int(window[0]), int(window[1]))
            self.npoints = 0
            self.nvert = 0
            self.link_sweeps = 0
            self.has_walls = walls is not None
            self.walls_arrays = self._eval_walls(walls) if walls is not None else None

        opts = dict(DEFAULT_OPTIONS)
        opts.update({k: v for k, v in (options or {}).items() if k in DEFAULT_OPTIONS})
        if self.has_walls:
            opts["tail"] = 0
        self.options = opts

        levels = [{"shape": tuple(grid.shape)}]
        while True:
            flags = mg._coarsen_flags(levels[-1]["shape"])
            if not any(flags):
                break
            levels[-1]["coarsen"] = flags
            cshape = tuple(n // 2 if f else n for n, f in zip(levels[-1]["shape"], flags))
            levels.append({"shape": cshape})
        levels[-1]["coarsen"] = (False, False)

        t_lev = -1
        if opts.get("tail") and not self.has_walls:
            t_lev = default_tail_level({"levels": levels})
            if t_lev <= 0:
                opts["tail"] = 0
                t_lev = -1
        self.tail_level = t_lev

        inf_tol = float(tol if tol_influence is None else tol_influence)
        mov_cfg = {
            "kind": MOVING_KINDS[kind],
            "deforming": int(self.deforming),
            "compat": int(self.deforming),
            "sigma": int(self.sigma),
            "has_walls": int(self.has_walls),
            "npoints": self.npoints,
            "nvert": self.nvert,
            "head_tip": int(self.swimmer.head_tip) if self.deforming else 0,
            "tail_tip": int(self.swimmer.tail_tip) if self.deforming else 0,
            "window_w": list(self.window),
            "link_sweeps": self.link_sweeps,
            "eps": self.eps,
            "weak_link": self.weak_link,
            "radius": float(radius),
            "density_ratio": self.density_ratio,
            "force": list(self.force),
            "amplitude": float(getattr(self.gait, "amplitude", 0.125)),
            "length": float(getattr(self.gait, "length", 1.0)),
            "period": float(getattr(self.gait, "period", 1.0)),
            "ramp_periods": float(getattr(self.gait, "ramp_periods", 1.0)),
            "inextensible": int(bool(getattr(self.gait, "inextensible", False))),
            "a_head": float(getattr(self.gait, "a_head", 0.82)),
            "a_tail": float(getattr(self.gait, "a_tail", 5.7)),
            "warm_pressure": int(bool(warm_pressure)),
            "warm_inf": int(bool(warm_inf)),
            "inf_tol": inf_tol,
            **self.influence_spec,
        }
        self.fringe = fringe
        if fringe is not None:     # the following window (fluidcraft.ref.fringe.Fringe): the velocity is damped before each step
            mov_cfg.update({
                "fringe_on": [int(a is not None) for a in fringe.ahead],
                "fringe_ahead": [0.0 if a is None else float(a) for a in fringe.ahead],
                "fringe_half": [1.0 if w is None else 0.5 * float(w) for w in fringe.width],
                "fringe_per": [float(v) for v in grid.lengths],
                "fringe_rate": float(fringe.rate(self.dt)),
                "fringe_reset": int(fringe.tau == 0.0),
            })
        config = {
            "ndim": 2, "n": list(grid.shape), "ghost": list(grid.ghost),
            "periodic": [int(p) for p in grid.periodic], "envs": self.envs,
            "h": h, "nu": self.nu, "dt": self.dt, "tol": float(tol), "maxiter": int(maxiter),
            "bounded": 0, "kind": [[0, 0], [0, 0]], "speed": [[0.0, 0.0], [0.0, 0.0]],
            "scheme": scheme_code(convection),
            "has_sigma": int(self.sigma), "forces": 0,
            "levels": len(levels), "lshape": [list(lev["shape"]) for lev in levels],
            "coarsen": [[int(f) for f in lev["coarsen"]] for lev in levels],
            "mg_f32": int(self.mg_dtype == np.float32), "sweeps": int(sweeps),
            "tail_level": self.tail_level, "options": opts, "moving": mov_cfg,
        }
        self.config = config
        self._s = ext.Flow(config)
        if self.tail_level > 0:
            ones = (jnp.ones(grid.shape, dtype=jnp.float64), jnp.ones(grid.shape, dtype=jnp.float64))
            hier_uni = hierarchy(ones, h, grid.periodic)
            tail = tail_matrix(hier_uni, self.tail_level, sweeps=sweeps)
            self._s.set("mg_tail", np.asarray(tail, dtype=self.mg_dtype, order="C"))
        if self.deforming:
            self._set("swimmer_s", self.swimmer.s)
            self._set("swimmer_width", self.swimmer.width)
        elif self.has_walls:
            d, n, b, dc = self.walls_arrays
            self._set("wall_d0", d[0])
            self._set("wall_d1", d[1])
            self._set("wall_dc", dc)
            self._set("wall_n00", n[0][0])
            self._set("wall_n01", n[0][1])
            self._set("wall_n10", n[1][0])
            self._set("wall_n11", n[1][1])
            self._set("wall_b0", b[0])
            self._set("wall_b1", b[1])
        self._s.reset_moving()

    def _eval_walls(self, walls):
        if isinstance(walls, tuple) and len(walls) == 4:
            return walls
        faces = [tuple(jnp.asarray(p) for p in self.grid.faces(d)) for d in range(2)]
        centres = tuple(jnp.asarray(p) for p in self.grid.centres())
        wall_d, wall_n, wall_b = [], [], []
        for d in range(2):
            dist, normal = walls.sdf(faces[d])
            wall_d.append(np.asarray(dist, dtype=np.float64))
            wall_n.append((np.asarray(normal[0], dtype=np.float64),
                           np.asarray(normal[1], dtype=np.float64)))
            wall_b.append(np.asarray(walls.velocity(faces[d])[d], dtype=np.float64))
        wall_dc = np.asarray(walls.sdf(centres)[0], dtype=np.float64)
        return (tuple(wall_d), tuple(wall_n), tuple(wall_b), wall_dc)

    def _set(self, name, a, dtype=np.float64):
        self._s.set(name, np.ascontiguousarray(np.asarray(a), dtype=dtype))

    def _env_shape(self):
        return [self.envs] + list(self.grid.shape)

    def set_state(self, u, phi=None, xc=(0.0, 0.0), q=(0.0, 0.0, 0.0), q_prev=None,
                  alpha: float = 0.0, t: float = 0.0):
        for d in range(2):
            a = np.broadcast_to(np.asarray(u[d], dtype=np.float64), tuple(self._env_shape()))
            self._set(f"u{d}", a)
        if phi is None:
            phi = np.zeros(self._env_shape(), dtype=np.float64)
        self._set("phi", np.broadcast_to(np.asarray(phi, dtype=np.float64), tuple(self._env_shape())))
        if isinstance(xc, (tuple, list)) and len(xc) == 2 and np.ndim(xc[0]) == 0:
            xc_arr = np.asarray([float(xc[0]), float(xc[1])], dtype=np.float64)
        else:
            xc_arr = np.asarray(xc, dtype=np.float64)
        self._set("xc", np.broadcast_to(xc_arr, (self.envs, 2)))
        q_arr = np.broadcast_to(np.asarray(q, dtype=np.float64), (self.envs, 3))
        self._set("q", q_arr)
        qp_arr = q_arr if q_prev is None else np.broadcast_to(np.asarray(q_prev, dtype=np.float64), (self.envs, 3))
        self._set("q_prev", qp_arr)
        self._set("alpha", np.broadcast_to(np.asarray(alpha, dtype=np.float64), (self.envs,)))
        self._set("t", np.broadcast_to(np.asarray(t, dtype=np.float64), (self.envs,)))
        self._s.reset_moving()
        self._s.clear_history()

    def state(self, squeeze: bool | None = None):
        if squeeze is None:
            squeeze = (self.envs == 1)
        shape = self._env_shape()
        u = tuple(self._s.get_f64(f"u{d}", shape) for d in range(2))
        phi = self._s.get_f64("phi", shape)
        xc = self._s.get_f64("xc", [self.envs, 2])
        q = self._s.get_f64("q", [self.envs, 3])
        q_prev = self._s.get_f64("q_prev", [self.envs, 3])
        alpha = self._s.get_f64("alpha", [self.envs])
        t = self._s.get_f64("t", [self.envs])
        if squeeze:
            u = (u[0][0], u[1][0])
            phi = phi[0]
            xc = (xc[0, 0], xc[0, 1])
            q = q[0]
            q_prev = q_prev[0]
            alpha = float(alpha[0])
            t = float(t[0])
        return u, phi, xc, q, q_prev, alpha, t

    def advance(self, nsteps: int):
        self._s.advance(int(nsteps))

    def synchronize(self):
        self._s.synchronize()

    def moving_history(self, squeeze: bool | None = None) -> dict:
        if squeeze is None:
            squeeze = (self.envs == 1)
        sums, iters = self._s.moving_history(self.envs)
        sums = np.asarray(sums)
        iters = np.asarray(iters).reshape(sums.shape[0], self.envs, 2, 4)
        if squeeze:
            sums = sums[:, 0, :]
            iters = iters[:, 0, :, :]
        return {
            "xc": sums[..., 0:2],
            "q": sums[..., 2:5],
            "alpha": sums[..., 5],
            "t": sums[..., 6],
            "frame": sums[..., 7:10],
            "c0": sums[..., 10:13],
            "c1": sums[..., 13:16],
            "imp1": sums[..., 16:19],
            "imp2": sums[..., 19:22],
            "net_source": sums[..., 22:24],
            "cg_iterations": iters,
        }
