"""The primary IB solver of K-IB: one unnested, restarted FGMRES on (phi, F) per
Heun stage, with a block lower-triangular preconditioner (one or two multigrid V-cycles for the pressure block,
(B~ + C)^-1 for the marker block). The discrete system is the one the nested solver of :mod:`fluidcraft.ref.markers.ib`
solves, so the converged answer is the same:

    A phi - D E^T F            = D mixed - sigma    (live cells; A = D(mu G .), fluidcraft.ref.poisson.weighted_operator)
    -E (mu G phi) + (E E^T + C) F = V - E mixed     (active markers; C the structure's part, or 0)

and u = mixed + E^T F - mu G phi. Eliminating phi gives (E P0 E^T + C) F = ..., the nested solver's system.
The residual is measured in velocity units, root-mean-square per row: the pressure rows times h / sqrt(live cells),
the marker rows times 1 / sqrt(active marker components), and the whole by the norm of the right-hand side so
weighted; FGMRES stops at ``|r| <= tol``. (Scaling each block by its own right-hand side, the first version, broke
down when one block's right-hand side is exactly zero, as the pressure block of a uniform start: an earlier run.)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg

from .. import ops
from .ib import Transfer
from ..poisson import weighted_operator


def fgmres(op, prec, b, x0, tol: float, m: int, max_cycles: int):
    """Right-preconditioned, restarted FGMRES(m) on flat vectors; stops when |b - op(x)| <= tol (the rows of
    ``op`` and ``b`` are pre-scaled). Returns ``(x, iterations)``; every iteration applies ``prec`` once."""
    L = b.shape[0]

    def cycle(state):
        x, its, _ = state
        r = b - op(x)
        beta = jnp.sqrt(jnp.sum(r * r))
        V = jnp.zeros((m + 1, L)).at[0].set(r / jnp.where(beta > 0, beta, 1.0))
        Z = jnp.zeros((m, L))
        H = jnp.zeros((m + 1, m))
        cs = jnp.zeros(m)
        sn = jnp.zeros(m)
        g = jnp.zeros(m + 1).at[0].set(beta)

        def cond(c):
            j, V, Z, H, cs, sn, g, res = c
            return (j < m) & (res > tol)

        def body(c):
            j, V, Z, H, cs, sn, g, res = c
            z = prec(V[j])
            Z = Z.at[j].set(z)
            w = op(z)
            hcol = jnp.zeros(m + 1)

            def mgs(i, carry):
                w, hcol = carry
                hij = jnp.where(i <= j, jnp.sum(w * V[i]), 0.0)
                return w - hij * V[i], hcol.at[i].set(hij)

            w, hcol = jax.lax.fori_loop(0, m, mgs, (w, hcol))
            hn = jnp.sqrt(jnp.sum(w * w))
            hcol = hcol.at[j + 1].set(hn)
            V = V.at[j + 1].set(w / jnp.where(hn > 0, hn, 1.0))

            def rot(i, hcol):
                a, bb = hcol[i], hcol[i + 1]
                act = i < j
                na = jnp.where(act, cs[i] * a + sn[i] * bb, a)
                nb = jnp.where(act, -sn[i] * a + cs[i] * bb, bb)
                return hcol.at[i].set(na).at[i + 1].set(nb)

            hcol = jax.lax.fori_loop(0, m, rot, hcol)
            a, bb = hcol[j], hcol[j + 1]
            den = jnp.sqrt(a * a + bb * bb)
            c_j = jnp.where(den > 0, a / jnp.where(den > 0, den, 1.0), 1.0)
            s_j = jnp.where(den > 0, bb / jnp.where(den > 0, den, 1.0), 0.0)
            hcol = hcol.at[j].set(den).at[j + 1].set(0.0)
            cs = cs.at[j].set(c_j)
            sn = sn.at[j].set(s_j)
            gj = g[j]
            g = g.at[j].set(c_j * gj).at[j + 1].set(-s_j * gj)
            H = H.at[:, j].set(hcol)
            return j + 1, V, Z, H, cs, sn, g, jnp.abs(g[j + 1])

        j, V, Z, H, cs, sn, g, res = jax.lax.while_loop(cond, body, (0, V, Z, H, cs, sn, g, beta))
        # the least-squares coefficients of the j columns taken (upper-triangular back substitution)
        Hm = H[:m, :]
        mask = jnp.arange(m) < j
        Hm = jnp.where(mask[:, None] & mask[None, :], Hm, jnp.eye(m))
        y = jax.scipy.linalg.solve_triangular(Hm, jnp.where(mask, g[:m], 0.0), lower=False)
        x = x + jnp.where(mask, y, 0.0) @ Z
        return x, its + j, res

    def cond_outer(state):
        x, its, res = state
        return (res > tol) & (its < m * max_cycles)

    x, its, res = jax.lax.while_loop(cond_outer, cycle, (x0, jnp.asarray(0), jnp.asarray(jnp.inf)))
    return x, its


def solve_stage(grid, mu, live, approx, X, active, mixed, sigma, V, C, minv, phi0, F0, tol: float, m: int = 10,
                max_cycles: int = 20, vcycles: int = 1):
    """One stage's (phi, F) by FGMRES; returns ``(u, phi, F, iterations, vcycles_total, residual)``, the last the
    true norm of the scaled residual |b - op(x)| at the answer (a check on the FGMRES recurrence)."""
    h = grid.h
    n = grid.ndim
    tr = Transfer(grid, X)
    M = X.shape[0]
    act = jnp.asarray(active)[:, None]
    A = weighted_operator(mu, h)
    shape = grid.shape
    N = 1
    for k in shape:
        N *= int(k)
    count = ops.fixed_sum(jnp.where(live, 1.0, 0.0))

    def project_const(p):
        return p - jnp.where(live, ops.fixed_sum(jnp.where(live, p, 0.0)) / count, 0.0)

    def split(x):
        return x[:N].reshape(shape), x[N:].reshape(M, n)

    def join(p, F):
        return jnp.concatenate([p.reshape(-1), F.reshape(-1)])

    def mu_grad(p):
        return tuple(w * g for w, g in zip(mu, ops.gradient(p, h)))

    def cmul(F):
        return 0.0 if C is None else (C @ F.reshape(-1)).reshape(M, n)

    b1 = jnp.where(live, ops.divergence(mixed, h) - sigma, 0.0)
    b2 = jnp.where(act, V - tr.interp(mixed), 0.0)
    w1 = h / jnp.sqrt(count)
    w2 = 1.0 / jnp.sqrt(jnp.maximum(ops.fixed_sum(jnp.where(act, 1.0, 0.0)) * n, 1.0))
    bn = jnp.sqrt(w1 * w1 * jnp.sum(b1 * b1) + w2 * w2 * jnp.sum(b2 * b2))
    sb = jnp.where(bn > 0, 1.0 / jnp.where(bn > 0, bn, 1.0), 1.0)
    s1, s2 = w1 * sb, w2 * sb

    def op(x):
        p, F = split(x)
        F = jnp.where(act, F, 0.0)
        e = tr.spread(F)
        r1 = A(p) - jnp.where(live, ops.divergence(e, h), 0.0)
        r2 = tr.interp(e) - tr.interp(mu_grad(p)) + cmul(F)
        r2 = jnp.where(act, r2, split(x)[1])
        return join(s1 * r1, s2 * r2)

    def prec(v):
        r1, r2 = split(v)
        r1 = r1 / s1
        r2 = r2 / s2
        y1 = approx(r1)
        for _ in range(vcycles - 1):
            y1 = y1 + approx(r1 - A(y1))
        y1 = project_const(y1)
        y2 = minv(jnp.where(act, r2 + tr.interp(mu_grad(y1)), 0.0))
        y2 = jnp.where(act, y2, r2)
        return join(y1, y2)

    x0 = join(phi0, jnp.where(act, F0, 0.0))
    bs = join(s1 * b1, s2 * b2)
    x, its = fgmres(op, prec, bs, x0, tol, m, max_cycles)
    rt = jnp.sqrt(jnp.sum((bs - op(x)) ** 2))
    phi, F = split(x)
    F = jnp.where(act, F, 0.0)
    e = tr.spread(F)
    u = tuple(a + c - g for a, c, g in zip(mixed, e, mu_grad(phi)))
    return u, phi, F, its, its * vcycles, rt


def solve_stage3(grid, mu, live, approx, X, active, mixed, sigma, V, Kt, Sf, c0: float, c1: float, R0f, minv_b, phi0,
                 F0, tol: float, m: int = 10, max_cycles: int = 20, vcycles: int = 1):
    """The stage-2 solve of a coupled step with the structure's update as a third block (option (ii)): one FGMRES on (phi, F, dq)
of

        A phi - D E^T F                    = D mixed - sigma
        -E (mu G phi) + E E^T F - c1 Sf^T dq = V - E mixed        (active markers)
        c0 Sf F + Kt dq                    = -R0f                (the structure's free unknowns)

    (Kt the tangent on the free unknowns, which may be indefinite). The preconditioner is block lower-triangular:
    V-cycles for the pressure block, then the marker-structure block solved exactly with B~ (``minv_b`` = B~^-1)
    through K_eff = Kt + c0 c1 Sf B~^-1 Sf^T. When Kt is nonsingular the solution is that of :func:`solve_stage`
    with C = c0 c1 Sf^T Kt^-1 Sf and V - c1 Sf^T Kt^-1 R0f. The structure rows are measured as F (divided by c0) and
    root-mean-square per row, like the other two blocks. Returns ``(u, phi, F, dq, iterations, vcycles_total,
    residual)``."""
    h = grid.h
    n = grid.ndim
    tr = Transfer(grid, X)
    M = X.shape[0]
    act = jnp.asarray(active)[:, None]
    A = weighted_operator(mu, h)
    shape = grid.shape
    N = 1
    for k in shape:
        N *= int(k)
    nf = Kt.shape[0]
    count = ops.fixed_sum(jnp.where(live, 1.0, 0.0))

    def project_const(p):
        return p - jnp.where(live, ops.fixed_sum(jnp.where(live, p, 0.0)) / count, 0.0)

    def split(x):
        return x[:N].reshape(shape), x[N:N + M * n].reshape(M, n), x[N + M * n:]

    def join(p, F, d):
        return jnp.concatenate([p.reshape(-1), F.reshape(-1), d])

    def mu_grad(p):
        return tuple(w * g for w, g in zip(mu, ops.gradient(p, h)))

    b1 = jnp.where(live, ops.divergence(mixed, h) - sigma, 0.0)
    b2 = jnp.where(act, V - tr.interp(mixed), 0.0)
    b3 = -R0f
    w1 = h / jnp.sqrt(count)
    w2 = 1.0 / jnp.sqrt(jnp.maximum(ops.fixed_sum(jnp.where(act, 1.0, 0.0)) * n, 1.0))
    w3 = 1.0 / (c0 * jnp.sqrt(jnp.maximum(float(nf), 1.0)))
    bn = jnp.sqrt(w1 * w1 * jnp.sum(b1 * b1) + w2 * w2 * jnp.sum(b2 * b2) + w3 * w3 * jnp.sum(b3 * b3))
    sb = jnp.where(bn > 0, 1.0 / jnp.where(bn > 0, bn, 1.0), 1.0)
    s1, s2, s3 = w1 * sb, w2 * sb, w3 * sb

    def op(x):
        p, F, d = split(x)
        F = jnp.where(act, F, 0.0)
        e = tr.spread(F)
        r1 = A(p) - jnp.where(live, ops.divergence(e, h), 0.0)
        r2 = tr.interp(e) - tr.interp(mu_grad(p)) - c1 * (Sf.T @ d).reshape(M, n)
        r2 = jnp.where(act, r2, split(x)[1])
        r3 = c0 * (Sf @ F.reshape(-1)) + Kt @ d
        return join(s1 * r1, s2 * r2, s3 * r3)

    # K_eff = Kt + c0 c1 Sf B~^-1 Sf^T (B~^-1 applied to the columns of Sf^T)
    binv_sft = jax.vmap(lambda col: minv_b(col.reshape(M, n)).reshape(-1), in_axes=1, out_axes=1)(Sf.T)
    keff = Kt + c0 * c1 * (Sf @ binv_sft)
    cho = jax.scipy.linalg.cho_factor(0.5 * (keff + keff.T))

    def prec(v):
        r1, r2, r3 = split(v)
        r1, r2, r3 = r1 / s1, r2 / s2, r3 / s3
        y1 = approx(r1)
        for _ in range(vcycles - 1):
            y1 = y1 + approx(r1 - A(y1))
        y1 = project_const(y1)
        r2p = jnp.where(act, r2 + tr.interp(mu_grad(y1)), 0.0)
        z = minv_b(r2p)
        y3 = jax.scipy.linalg.cho_solve(cho, r3 - c0 * (Sf @ z.reshape(-1)))
        y2 = minv_b(jnp.where(act, r2p + c1 * (Sf.T @ y3).reshape(M, n), 0.0))
        y2 = jnp.where(act, y2, r2)
        return join(y1, y2, y3)

    x0 = join(phi0, jnp.where(act, F0, 0.0), jnp.zeros(nf))
    bs = join(s1 * b1, s2 * b2, s3 * b3)
    x, its = fgmres(op, prec, bs, x0, tol, m, max_cycles)
    rt = jnp.sqrt(jnp.sum((bs - op(x)) ** 2))
    phi, F, d = split(x)
    F = jnp.where(act, F, 0.0)
    e = tr.spread(F)
    u = tuple(a + c - g for a, c, g in zip(mixed, e, mu_grad(phi)))
    return u, phi, F, d, its, its * vcycles, rt
