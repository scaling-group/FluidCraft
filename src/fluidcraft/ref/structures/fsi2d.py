"""Strong coupling of a flexible structure (ref/structures/solid.py) and the immersed flow.

One time step is a Dirichlet-Neumann fixed point on the interface vertex positions ``x`` at ``t_{n+1}``:

1. from an input ``x~`` the interface velocity and acceleration follow by Newmark from the structure's state
   at ``t_n``;
2. the fluid takes one step (the bounded BDIM step) with the structure immersed at ``x~`` with that velocity,
   together with fixed bodies (union: every face takes the nearer body);
3. the load on the interface vertices is ``J^T`` of the momentum exchange on the faces the structure owns,
   ``-rho_f h^n impulse / dt`` with the localized impulse of :func:`fluidcraft.ref.structures.thin_body.body_impulse`, less the
   momentum change of the fluid carried in the structure's band, ``rho_f h^n (1 - mu0) (u_{n+1} - u_n) / dt``
   (``band_inertia="give_back"``, the default; it depends on the iterate, so the treatment is implicit at
   convergence, section 3.3);
4. the structure takes one generalized-alpha step under that load; its interface positions are ``x = S(F(x~))``.

The residual ``r = x - x~`` is driven to zero by IQN-ILS (Degroote, Bathe & Vierendeels 2009) with the
columns of the last ``reuse`` time steps kept. The first iteration of a step without columns is a relaxation
``x~ + omega r``. The predictor is the structure's Newmark predictor.

``Interface``: which structural unknowns are the x and y of each surface vertex, the surface elements, the
half thickness and whether the surface is a closed solid boundary (``closed``) or an open thin sheet.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .. import bdim
from . import solid, thin_body
from ..boundary import make_bounded_immersed_step
from ..grid import Grid


@dataclass(frozen=True)
class Interface:
    vertex_dofs: np.ndarray      # (Nv, 2) structural unknowns of the vertex positions
    elements: np.ndarray         # (E, 2) segments
    half: np.ndarray             # (Nv,) half thickness (open sheets)
    closed: bool = False
    end: str = "round"           # open ends: "round" cap or "flat" (square tail; T2 revision 2)


def union_immersion(grid: Grid, parts, eps_cells: float):
    """Every face takes the part with the smallest signed distance; returns the immersion and owner masks."""
    n = grid.ndim
    dist, normal, body, owner = [], [], [], []
    for d in range(n):
        ds = jnp.stack([p.dist[d] for p in parts])
        k = jnp.argmin(ds, axis=0)
        dist.append(jnp.min(ds, axis=0))
        normal.append(tuple(jnp.choose(k, [p.normal[d][e] for p in parts], mode="clip") for e in range(n)))
        body.append(jnp.choose(k, [p.body[d] for p in parts], mode="clip"))
        owner.append(k)
    imm = bdim.immersion(dist, normal, body, eps_cells * grid.h, jnp.zeros(grid.shape, dtype=dist[0].dtype))
    return imm, owner


def with_dilation(imm: bdim.Immersion, grid: Grid) -> bdim.Immersion:
    """The projection's divergence target ``sigma = (1 - mu0_c) D b`` at the cell centres (Gazzola et al. 2011;
    the deforming body of :mod:`fluidcraft.ref.free_body` does the same): a deforming structure changes the volume of
    the fluid it carries, and without this the incompressible projection pushes back on every such deformation
    (the fixed-point map had a gain of 70 along a random interface direction). ``mu0_c`` is the
    mean of the face weights of the cell."""
    from .. import ops
    n = grid.ndim
    mu_c = sum(m + ops._next(m, d) for d, m in enumerate(imm.mu0)) / (2.0 * n)
    sigma = (1.0 - mu_c) * ops.divergence(imm.body, grid.h)
    return bdim.Immersion(imm.mu0, imm.mu1n, imm.body, sigma, imm.dist, imm.normal)


def structure_modes(model: solid.Model, k: int):
    """The ``k`` lowest free-vibration modes at the reference state, mass-normalized: (n, k)."""
    from scipy.linalg import eigh
    K = np.asarray(solid.stiffness(model, jnp.asarray(model.q0)))
    M = np.asarray(solid.mass_matrix(model))
    free = ~np.asarray(model.fixed)
    Kf, Mf = K[np.ix_(free, free)], M[np.ix_(free, free)]
    if np.min(np.linalg.eigvalsh(Mf)) <= 0.0:        # a massless (or negative-mass) model: stiffness modes
        w, v = eigh(Kf, subset_by_index=[0, k - 1])
    else:
        w, v = eigh(Kf, Mf, subset_by_index=[0, k - 1])
    phi = np.zeros((model.n, k))
    phi[free] = v
    return phi


def make_fsi(grid: Grid, nu: float, dt: float, bc, fixed: bdim.Immersion | None, model: solid.Model,
             iface: Interface, rho_f: float, eps_cells: float = 1.0, rho_inf: float = 0.9,
             inflow_factor=None, convection=None, tol_cg: float = 1e-10, maxiter_cg: int = 1000,
             robin_modes: int = 0, band_inertia: str = "give_back", fluid_velocity: str = "mean",
             robin_local: bool = False, robin_band_sign: float = 1.0, force_time: str = "step"):
    """Returns ``evaluate(state, x~) -> (x, aux)``, the fixed-point map of one step, and helpers.

    ``state = (u, phi, q, v, a, t)``. ``aux`` carries the new fluid state, the structure state, the loads,
    the total fluid force on all bodies (localized momentum exchange plus the band inertia, times ``rho_f``) and
    the CG iterations.
    """
    p = solid.galpha(rho_inf)
    beta, gamma = p["beta"], p["gamma"]
    # the divergence target of the deforming structure (with_dilation) changes the volume of the live region:
    # with an outflow side the outflow correction takes it up ("balance"); in a closed box the CG projects the
    # live constant out (without either, the projection had no solution)
    has_outflow = any(side is not None and any(sd.kind == "outflow" for sd in side) for side in bc)
    fstep = make_bounded_immersed_step(grid, nu, dt, bc, convection=convection, tol=tol_cg,
                                       maxiter=maxiter_cg, inflow_factor=inflow_factor,
                                       outflow="balance" if has_outflow else "all", compatible=True)
    sstep_cache = {}
    vd = jnp.asarray(iface.vertex_dofs)
    n = grid.ndim
    vol = grid.h ** n

    def interface_kinematics(x_t, q, v, a):
        """The velocity the fluid sees and the iterate's Newmark acceleration.

        The fluid is driven by the mean velocity of the step, (x~ - x_n) / dt (``fluid_velocity="mean"``,
        default): the Newmark velocity carries the period-2 part of the accelerations, which the band turned
        into a period-2 force that grew (smooth displacement, force
        alternating step by step). ``"newmark"`` keeps the Newmark velocity."""
        xn, vn, an = q[vd], v[vd], a[vd]
        acc = (x_t - xn - dt * vn - dt * dt * (0.5 - beta) * an) / (beta * dt * dt)
        if fluid_velocity == "mean":
            vel = (x_t - xn) / dt
        else:
            vel = vn + dt * ((1.0 - gamma) * an + gamma * acc)
        return vel, acc

    def mesh_at(x_t):
        return thin_body.Mesh(x_t, iface.elements, jnp.asarray(iface.half))

    def loads_dofs(load_v):
        return jnp.zeros(model.n).at[vd].add(load_v)

    am = p["am"]
    mmat_s = solid.mass_matrix(model)
    phi_m = jnp.asarray(structure_modes(model, max(robin_modes, 1)))

    def immersion_at(x_t, vel):
        imm_s, tr = thin_body.measure_open(grid, mesh_at(x_t), vel, eps_cells, closed=iface.closed,
                                      pin=not iface.closed, end=iface.end)
        parts = [imm_s] if fixed is None else [imm_s, fixed]
        imm, owner = union_immersion(grid, parts, eps_cells)
        imm = with_dilation(imm, grid)
        if fixed is None:
            own = tuple(jnp.ones_like(imm.mu0[d]) for d in range(n))
        else:
            own = tuple(0.5 * (1.0 + jnp.tanh((fixed.dist[d] - imm_s.dist[d]) / grid.h)) for d in range(n))
        return imm_s, tr, imm, own

    def robin_mass(state):
        """The modal added mass at the start of the step (the Schur complement on structural modes, as a
        Robin term): each mode's unit velocity in the band, projected; the localized impulse less the band
        inertia, mapped back by J^T and onto the modes. Returns (n, n) in the structural unknowns."""
        from ..boundary import poisson_weights
        from ..poisson import solve_weighted
        from .. import ops
        q = state[2]
        imm_s, tr, imm, own = immersion_at(q[vd], jnp.zeros((len(iface.vertex_dofs), n)))
        mu = poisson_weights(imm, grid)
        cols = []
        for j in range(robin_modes):
            e = tr.apply(phi_m[vd, j])
            w = bdim.mix_linear(e, imm, grid.h)
            sig = with_dilation(bdim.with_body(imm, e), grid).sigma
            ph, _, _ = solve_weighted(ops.divergence(w, grid.h) - sig, mu, grid.h, tol=tol_cg,
                                      maxiter=maxiter_cg, periodic=grid.periodic, compatible=True)
            g = ops.gradient(ph, grid.h)
            resp = tuple(w[d] - mu[d] * g[d] for d in range(n))
            sub = 1.0 if band_inertia in ("give_back", "implicit") else 0.0
            loc = tuple(own[d] * (w[d] + (1.0 - imm.mu0[d]) * g[d] - sub * (1.0 - imm.mu0[d]) * resp[d])
                        for d in range(n))
            fv = tr.transpose(tuple(rho_f * vol * c for c in loc))       # per unit modal acceleration
            cols.append(jnp.zeros(model.n).at[vd].add(fv))
        if not cols:
            cols = [jnp.zeros(model.n)]
        A = phi_m[:, :len(cols)].T @ jnp.stack(cols, 1)                  # (k, k)
        A = 0.5 * (A + A.T)
        ev, evec = jnp.linalg.eigh(A)
        A = (evec * jnp.maximum(ev, 0.0)) @ evec.T
        # modal coordinates from the interface displacements alone (least squares on the modes' interface
        # shapes), so that the Robin term is a function of the interface on both sides and cancels exactly at
        # the fixed point: M_R = S^T B^T A B S, B = pinv(Phi_interface)
        k = A.shape[0]
        B = jnp.linalg.pinv(phi_m[vd][..., :k].reshape(-1, k))            # (k, 2 Nv)
        Bd = jnp.zeros((k, model.n)).at[:, vd.ravel()].add(B)             # (k, n)
        m_r = Bd.T @ A @ Bd
        if robin_local:
            # the fluid carried in the band, lumped through J: J^T diag(rho h^n (1 - mu0) own) J on the
            # interface dofs (the added mass of the short modes the structural modes do not cover)
            nv = len(iface.vertex_dofs)
            eye = jnp.eye(2 * nv).reshape(2 * nv, nv, n)

            def col(e):
                be = tr.apply(e)
                return tr.transpose(tuple(rho_f * vol * own[d] * (1.0 - imm.mu0[d]) * be[d] for d in range(n)))

            ml = jax.vmap(col)(eye).reshape(2 * nv, 2 * nv)
            # robin_band_sign = +1: the band mass as a preconditioner on both sides; -1 (T2 revision 2, form B,
            # diagnosis only): the linear part of the implicit band term moved onto the structure's own unknown
            m_r = m_r.at[vd.ravel()[:, None], vd.ravel()[None, :]].add(robin_band_sign * 0.5 * (ml + ml.T))
        # the fluid sees the step's mean velocity, so its inertia acts on (x~ - x_n) / dt^2; the structure's
        # mass term on (1 - am) a_{n+1} = (1 - am) (x~ - x_pred) / (beta dt^2): scale to match
        return m_r * (beta / (1.0 - am))

    def evaluate(state, x_t, m_robin=None):
        u, phi, q, v, a, t = state[:6]
        fbar_prev = state[6] if len(state) > 6 else None
        vel, acc = interface_kinematics(x_t, q, v, a)
        # no pocket pinning for a closed solid: its discrete reach sets would make the fixed-point map jump
        imm_s, tr = thin_body.measure_open(grid, mesh_at(x_t), vel, eps_cells, closed=iface.closed,
                                      pin=not iface.closed, end=iface.end)
        parts = [imm_s] if fixed is None else [imm_s, fixed]
        imm, owner = union_immersion(grid, parts, eps_cells)
        imm = with_dilation(imm, grid)
        if inflow_factor is None:
            u2, phi2, st = fstep(u, phi, imm)
        else:
            u2, phi2, st = fstep(u, phi, imm, t=t)
        imp = thin_body.body_impulse(st, imm, grid.h)     # localized: zero where mu0 = 1
        # share of each face's exchange that goes to the structure: a smooth partition between it and the fixed
        # bodies (a hard nearest-body switch flips faces near the junction with the cylinder as the flag moves
        # by 1e-7 and made the fixed-point map discontinuous)
        if fixed is None:
            own = tuple(jnp.ones_like(imm.mu0[d]) for d in range(n))
        else:
            own = tuple(0.5 * (1.0 + jnp.tanh((fixed.dist[d] - imm_s.dist[d]) / grid.h)) for d in range(n))
        exch = tuple(-own[d] * rho_f * vol * imp[d] / dt for d in range(n))
        # the fluid fraction (1 - mu0) of the band moves with the body: its momentum change over the step,
        # (1 - mu0) (u_{n+1} - u_n), is inertia of fluid carried by the structure, not a force on it; give it
        # back from the fluid fields themselves (a Newmark estimate J (v~ - v_n) missed the projection's share
        # of u_n in the band and grew a period-2 mode)
        if band_inertia == "implicit":
            # T2 revision 2: the structure keeps rho_s; the band fluid's momentum change if it moves with the
            # body, J v - u_n (v: the velocity the fluid sees, u_n: the fluid at t_n with the projection's
            # share), returned as a linear function of the iterate. With the same J and the same iterate as the
            # impulse, it cancels the b-dependent part of the impulse on the faces with mu0 = 0
            bvel = imm_s.body
            band = tuple(own[d] * rho_f * vol * (1.0 - imm.mu0[d]) * (bvel[d] - u[d]) / dt for d in range(n))
        elif band_inertia == "give_back":
            # (default) the fluid inside the structure's band is not part of it: its momentum change is returned
            band = tuple(own[d] * rho_f * vol * (1.0 - imm.mu0[d]) * (u2[d] - u[d]) / dt for d in range(n))
        elif band_inertia == "none":
            # diagnosis only: the band fluid's inertia stays in the fluid and the structure keeps rho_s
            band = tuple(jnp.zeros_like(imm.mu0[d]) for d in range(n))
        else:
            # "carried": the band fluid keeps its inertia and the caller reduces the structure's density by it.
            # At rho_s = rho_f the structure is then massless and the Dirichlet-Neumann map's gain is ~1e6
            # (no step converged)
            band = tuple(jnp.zeros_like(imm.mu0[d]) for d in range(n))
        load_v = tr.transpose(tuple(e + b for e, b in zip(exch, band)))
        f_bar = loads_dofs(load_v)
        f_dofs = f_bar
        if force_time == "extrapolate" and fbar_prev is not None:
            # T2 revision 2: the impulse is the step's mean force (second order at t_{n+1/2}); generalized-alpha
            # takes the load at t_{n+1-af}: extrapolate linearly with the previous step's mean
            f_dofs = f_bar + (0.5 - p["af"]) * (f_bar - fbar_prev)
        if m_robin is not None:
            # Robin term: M_R a_{n+1} on the left, M_R a(x~) on the right (M_R sees only the interface dofs, so
            # a(x~) needs only the iterate's interface accelerations); equal at the fixed point
            a_it = jnp.zeros(model.n).at[vd].set(acc)
            f_dofs = f_dofs + m_robin @ ((1.0 - am) * a_it + am * a)
        step = solid.make_dynamic_step(model, dt, rho_inf, extra_force=lambda _t, f=f_dofs: f,
                                       extra_mass=m_robin)
        q2, v2, a2, its, res = step(q, v, a, t)
        # total fluid force on every body: the localized momentum exchange plus the band inertia given back
        sl = grid.interior
        force = jnp.stack([jnp.sum((-rho_f * vol * imp[d] / dt)[sl]) + jnp.sum(band[d][sl]) for d in range(n)])
        # (the fixed bodies' own band fluid is at rest, so only the structure's band inertia is given back)
        fluid_ke = 0.5 * rho_f * vol * sum(jnp.sum((imm.mu0[d] * u2[d] * u2[d])[sl]) for d in range(n))
        fluid_ke_all = 0.5 * rho_f * vol * sum(jnp.sum((u2[d] * u2[d])[sl]) for d in range(n))
        aux = {"u": u2, "phi": phi2, "q": q2, "v": v2, "a": a2, "force": force, "load": load_v, "fbar": f_bar,
               "fluid_ke": fluid_ke, "fluid_ke_all": fluid_ke_all,
               "cg": st["iterations"], "newton": its, "newton_res": res}
        return q2[vd], aux

    return _Evaluator(jax.jit(evaluate), jax.jit(robin_mass) if (robin_modes > 0 or robin_local) else None)


class _Evaluator:
    """The jitted fixed-point map; ``robin_mass`` is set when the Robin term is on."""

    def __init__(self, fn, robin_mass):
        self.fn = fn
        if robin_mass is not None:
            self.robin_mass = robin_mass

    def __call__(self, *args):
        return self.fn(*args)


@dataclass
class IQN:
    """IQN-ILS state: difference columns of residuals ``V`` and outputs ``W``, grouped by time step."""

    reuse: int = 4
    omega: float = 0.05
    filter: float = 1e-8
    groups: list = None

    def __post_init__(self):
        self.groups = []

    def columns(self):
        if not self.groups:
            return None, None
        V = np.concatenate([g[0] for g in self.groups], axis=1)
        W = np.concatenate([g[1] for g in self.groups], axis=1)
        return V, W


def _filter(V, W, eps):
    """QR filtering of the IQN columns (Haelterman et al. 2016): drop, newest first kept, every column whose
    diagonal of R falls below ``eps`` times the largest; returns ``(None, None)`` if none is left."""
    keep = []
    for j in range(V.shape[1]):
        cols = keep + [j]
        _, R = np.linalg.qr(V[:, cols])
        d = np.abs(np.diag(R))
        if d[-1] > eps * d.max():
            keep = cols
    if not keep:
        return None, None
    return V[:, keep], W[:, keep]


def coupled_step(evaluate, state, x_pred, x_n, dt: float, iqn: IQN, tol: float, abs_tol: float,
                 maxit: int = 50, q_pred=None):
    """One coupled step; if IQN does not converge with the kept columns, the step is redone once from the
    predictor with no old columns and the record says so (``rescued``)."""
    out = _coupled_step(evaluate, state, x_pred, x_n, dt, iqn, tol, abs_tol, maxit)
    if out[2]["converged"]:
        return out
    iqn.groups.clear()
    out2 = _coupled_step(evaluate, state, x_pred, x_n, dt, iqn, tol, abs_tol, maxit)
    out2[2]["rescued"] = True
    out2[2]["iterations"] += out[2]["iterations"]
    return out2


def _coupled_step(evaluate, state, x_pred, x_n, dt: float, iqn: IQN, tol: float, abs_tol: float,
                  maxit: int = 50):
    """Iterate one step until ``|r| <= tol |x - x_n| + abs_tol`` (2-norms over the interface vertices).

    ``x_n``: the interface positions at ``t_n``. Returns the new state (the fluid of the last evaluation, the
    structure it drove), its ``aux`` and a record of the iterations.
    """
    x_t = jnp.asarray(x_pred)
    shape = x_t.shape
    xn = np.asarray(x_n).ravel()
    res_hist, Vn, Wn = [], [], []
    r_prev = x_prev = None
    converged = False
    best = None
    m_robin = evaluate.robin_mass(state) if hasattr(evaluate, "robin_mass") else None
    for k in range(maxit):
        x, aux = evaluate(state, x_t) if m_robin is None else evaluate(state, x_t, m_robin)
        x_np, xt_np = np.asarray(x).ravel(), np.asarray(x_t).ravel()
        r = x_np - xt_np
        rn = float(np.linalg.norm(r))
        res_hist.append(rn)
        if np.isfinite(rn) and (best is None or rn < best[0]):
            best = (rn, aux)
        if rn <= tol * float(np.linalg.norm(x_np - xn)) + abs_tol:
            converged = True
            break
        if r_prev is not None:
            Vn.append(r - r_prev)
            Wn.append(x_np - x_prev)
        r_prev, x_prev = r, x_np
        if not np.all(np.isfinite(r)):
            break
        Vo, Wo = iqn.columns()
        V = np.stack(Vn[::-1], 1) if Vn else None          # newest first
        W = np.stack(Wn[::-1], 1) if Wn else None
        if Vo is not None:
            V = Vo if V is None else np.concatenate([V, Vo], 1)
            W = Wo if W is None else np.concatenate([W, Wo], 1)
        if V is not None:
            V, W = _filter(V, W, iqn.filter)
        if V is None:
            new = xt_np + iqn.omega * r
        else:
            c, *_ = np.linalg.lstsq(V, -r, rcond=None)
            new = x_np + W @ c
        x_t = jnp.asarray(new.reshape(shape))
    if Vn and np.all(np.isfinite(np.stack(Vn))):
        iqn.groups.insert(0, (np.stack(Vn, 1), np.stack(Wn, 1)))
        del iqn.groups[iqn.reuse:]
    if not converged and best is not None:      # an unconverged step keeps its best iterate, not the last
        rn, aux = best
    new_state = (aux["u"], aux["phi"], aux["q"], aux["v"], aux["a"], state[5] + dt)
    if len(state) > 6:                          # the step's mean load, for force_time="extrapolate"
        new_state = new_state + (aux["fbar"],)
    return new_state, aux, {"iterations": k + 1, "residual": rn, "converged": converged}


def predictor_full(q, v, a, dt: float, rho_inf: float):
    """Newmark predictor of all structural unknowns (zero new acceleration)."""
    beta = solid.galpha(rho_inf)["beta"]
    return q + dt * v + dt * dt * (0.5 - beta) * a


def predictor(q, v, a, dt: float, vd, rho_inf: float):
    """Newmark predictor of the interface positions (zero new acceleration)."""
    beta = solid.galpha(rho_inf)["beta"]
    return (q + dt * v + dt * dt * (0.5 - beta) * a)[jnp.asarray(vd)]
