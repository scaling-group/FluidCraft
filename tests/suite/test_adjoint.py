"""Whole-step differentiability of the reference layer (fluidcraft.ref.adjoint).

A channel with a parabolic inflow, a convective outflow and a cylinder that heaves and rotates with a
prescribed motion (``fluidcraft.ref.prescribed_rigid``), on the bounded projection-BDIM step with the default
convection scheme. Parameters of four kinds: the inflow amplitude ``a``, the cylinder radius ``R``
(geometry: through ``mu0``, ``mu1`` and the Poisson operator), the heave amplitude ``A`` (moving
geometry) and the rotation rate ``Om`` (body velocity). The objective is the kinetic energy in a window
behind the cylinder, averaged over the steps, plus its value at the end.

Checks: the forward run is unchanged bit for bit; the Taylor remainder falls at second order over 1,
10 and 100 steps; central differences agree with the gradient; the tangent and the adjoint pass the
dot-product test; the gradient converges with the CG tolerance; the checkpointing variants give the
same gradient; the implicit conduction of the temperature is differentiable too.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.ref import adjoint, bdim, boundary, heat, ops, stepper
from fluidcraft.ref.free_body import RigidBody, Walls, make_coupled_step
from fluidcraft.ref.hinged import Hinge, initial_state, make_hinged_step
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import solve_weighted
from fluidcraft.ref.prescribed_rigid import PrescribedBody, hydrodynamic_force, make_prescribed_step

NX, NY = 48, 24
H = 1.0 / NY
NU = 0.01
DT = 0.25 * H
P0 = np.array([1.0, 0.12, 0.05, 0.5])           # a, R, A, Om
SCALE = np.array([1.0, 0.1, 0.1, 10.0])         # e = 1 is a large change of each parameter
NAMES = ("inflow", "radius", "heave", "rotation")


def _grid():
    return Grid.bounded((NX, NY), H, align=8)


def _bc():
    return ((Side("inflow", lambda q: (4.0 * q[1] * (1.0 - q[1]), np.zeros_like(q[1]))),
             Side("outflow", speed=2.0 / 3.0)), (Side("wall"), Side("wall")))


def _disc(radius):
    def sdf(points, xc):
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        r = jnp.sqrt(dx * dx + dy * dy + 1e-300)
        return r - radius, (dx / r, dy / r)
    return sdf


def _body(p):
    a, radius, amp, om = p[0], p[1], p[2], p[3]
    w = 2.0 * math.pi
    return PrescribedBody(_disc(radius),
                          position=lambda t: (jnp.asarray(0.5), 0.5 + amp * jnp.sin(w * t)),
                          velocity=lambda t: jnp.stack([0.0 * t, amp * w * jnp.cos(w * t), om + 0.0 * t]))


def _step(p, poisson=adjoint.solve_weighted_diff, tol=1e-12, ownership="mask"):
    grid = _grid()
    return make_prescribed_step(grid, NU, DT, _bc(), _body(p), inflow_factor=lambda t: p[0], tol=tol,
                                poisson=poisson, ownership=ownership)


def _initial():
    grid = _grid()
    y = grid.faces(0)[1]
    return boundary.make_fill(grid, _bc())((jnp.asarray(4.0 * y * (1.0 - y)), jnp.zeros(grid.shape)))


def _window():
    grid = _grid()
    x, y = grid.centres()
    return jnp.asarray(((x > 0.7) & (x < 1.6) & (y > 0.2) & (y < 0.8)).astype(np.float64))


def _energy(u, win):
    return 0.5 * H * H * ops.fixed_sum(win * (u[0] ** 2 + u[1] ** 2))


def objective(p, nsteps, poisson=adjoint.solve_weighted_diff, tol=1e-12, segment=None, checkpoint=True,
              u0=None):
    """Mean window energy over the steps plus the final one."""
    step = _step(p, poisson, tol)
    win = _window()
    u0 = _initial() if u0 is None else u0

    def body(carry, k):
        u, phi = carry
        u, phi, _ = step(u, phi, k * DT)
        return (u, phi), _energy(u, win)

    (u, _), e = adjoint.rollout(body, (u0, jnp.zeros(u0[0].shape)), nsteps, segment=segment,
                                checkpoint=checkpoint)
    return jnp.mean(e) + _energy(u, win)


def _taylor(f, g_dot, p, d, eps):
    j0 = float(f(p))
    rem, fd = [], []
    for e in eps:
        jp, jm = float(f(p + e * d)), float(f(p - e * d))
        rem.append(abs(jp - j0 - e * g_dot))
        fd.append(abs((jp - jm) / (2.0 * e) - g_dot) / abs(g_dot))
    return j0, rem, fd


def _orders(rem, eps, floor):
    """Observed orders between consecutive ``eps`` (None where a remainder is at or below ``floor``)."""
    out = []
    for k in range(len(eps) - 1):
        if rem[k] > floor and rem[k + 1] > floor:
            out.append(math.log(rem[k] / rem[k + 1]) / math.log(eps[k] / eps[k + 1]))
        else:
            out.append(None)
    return out


def _second_order_run(orders, low=1.8, high=2.2):
    """Length of the longest run of consecutive orders in ``[low, high]`` (decades of second order)."""
    best = run = 0
    for o in orders:
        run = run + 1 if o is not None and low <= o <= high else 0
        best = max(best, run)
    return best


EPS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
FLOOR = 1e-14      # relative to |J|: the round-off floor of the remainder (CG tolerance 1e-12)


def _check_taylor(nsteps, which):
    f = jax.jit(lambda p: objective(p, nsteps))
    g = jax.jit(jax.grad(lambda p: objective(p, nsteps)))
    p = jnp.asarray(P0)
    grad = np.asarray(g(p))
    for i in which:
        d = jnp.zeros(4).at[i].set(SCALE[i])
        g_dot = float(grad[i] * SCALE[i])
        j0, rem, fd = _taylor(f, g_dot, p, d, EPS)
        orders = _orders(rem, EPS, FLOOR * abs(j0))
        assert _second_order_run(orders) >= 2, (NAMES[i], orders, rem)
        assert min(fd) <= 1e-6, (NAMES[i], fd)


def test_forward_is_unchanged_bit_for_bit():
    """The differentiable solver runs the forward arithmetic of ``solve_weighted``: same bits, 10 steps."""
    p = jnp.asarray(P0)
    u0 = _initial()

    def run(poisson):
        step = _step(p, poisson)

        def body(k, s):
            return step(s[0], s[1], k * DT)[:2]

        return jax.jit(lambda u: jax.lax.fori_loop(0, 10, body, (u, jnp.zeros(u[0].shape))))(u0)

    (u_a, phi_a), (u_b, phi_b) = run(None), run(adjoint.solve_weighted_diff)
    for a, b in zip(u_a, u_b):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert np.array_equal(np.asarray(phi_a), np.asarray(phi_b))


def test_forward_is_unchanged_periodic_step():
    grid = Grid.periodic_box(32, 2)
    imm = bdim.measure(grid, _periodic_disc, _spin)
    u0 = _periodic_initial(grid)

    def run(poisson):
        step = stepper.make_immersed_step(grid.h, 0.05, 0.02, tol=1e-12, poisson=poisson)
        return jax.jit(lambda u: jax.lax.fori_loop(0, 10, lambda k, s: step(s[0], s[1], imm)[:2],
                                                   (u, jnp.zeros(grid.shape))))(u0)

    (u_a, phi_a), (u_b, phi_b) = run(None), run(adjoint.solve_weighted_diff)
    for a, b in zip(u_a, u_b):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert np.array_equal(np.asarray(phi_a), np.asarray(phi_b))


def _periodic_disc(points):
    x, y = points[0] - np.pi, points[1] - np.pi
    r = np.hypot(x, y)
    rs = np.where(r > 0.0, r, 1.0)
    return r - 1.0, (x / rs, y / rs)


def _spin(points):
    return (-0.3 * (points[1] - np.pi), 0.3 * (points[0] - np.pi))


def _periodic_initial(grid):
    xf, yf = grid.faces(0)
    xg, _ = grid.faces(1)
    return (jnp.asarray(1.0 + 0.1 * np.sin(yf)), jnp.asarray(0.1 * np.cos(xg)))


def test_poisson_solve_tangent_and_adjoint():
    """The solve alone: JVP in ``rhs`` and ``mu`` against central differences of the solution (its
    gradient, which the constant does not reach), and the dot-product test of JVP against VJP."""
    grid = Grid.periodic_box(32, 2)
    h = grid.h
    imm = bdim.measure(grid, _periodic_disc, _spin)
    rng = np.random.default_rng(3)
    live = np.asarray(imm.mu0[0] + imm.mu0[1]) > 0.0
    rhs = jnp.asarray(np.where(live, rng.standard_normal(grid.shape), 0.0))
    rhs = rhs - jnp.where(jnp.asarray(live), jnp.sum(rhs) / live.sum(), 0.0)
    mu = imm.mu0
    d_rhs = jnp.asarray(np.where(live, rng.standard_normal(grid.shape), 0.0))
    d_rhs = d_rhs - jnp.where(jnp.asarray(live), jnp.sum(d_rhs) / live.sum(), 0.0)   # stays solvable
    # relative changes of the weights, so that a small perturbation keeps every weight positive
    d_mu = tuple(m * jnp.asarray(rng.uniform(-1.0, 1.0, grid.shape)) for m in mu)

    @jax.jit
    def flux(r, m):
        phi = adjoint.solve_weighted_diff(r, m, h, tol=1e-13)[0]
        return tuple(a * g for a, g in zip(m, ops.gradient(phi, h)))

    _, tangent = jax.jit(lambda r, m, dr, dm: jax.jvp(flux, (r, m), (dr, dm)))(rhs, mu, d_rhs, d_mu)
    e = 1e-4
    plus = flux(rhs + e * d_rhs, tuple(m + e * d for m, d in zip(mu, d_mu)))
    minus = flux(rhs - e * d_rhs, tuple(m - e * d for m, d in zip(mu, d_mu)))
    for t, a, b in zip(tangent, plus, minus):
        fd = (a - b) / (2.0 * e)
        assert float(jnp.max(jnp.abs(fd - t))) <= 1e-6 * float(jnp.max(jnp.abs(t)))
    # dot-product test of the solve's linearisation
    w = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    _, vjp = jax.vjp(flux, rhs, mu)
    c_rhs, c_mu = vjp(w)
    lhs = sum(float(jnp.sum(a * b)) for a, b in zip(w, tangent))
    rhs_side = float(jnp.sum(c_rhs * d_rhs)) + sum(float(jnp.sum(a * b)) for a, b in zip(c_mu, d_mu))
    assert abs(lhs - rhs_side) <= 1e-10 * max(abs(lhs), abs(rhs_side))


@pytest.mark.parametrize("nsteps", [1, 10])
def test_taylor_every_parameter(nsteps):
    _check_taylor(nsteps, range(4))


def test_taylor_100_steps():
    _check_taylor(100, range(4))


@pytest.mark.parametrize("nsteps", [1, 10])
def test_tangent_and_adjoint_pass_the_dot_product_test(nsteps):
    """``<w, J v>`` (forward mode) against ``<J^T w, v>`` (reverse mode) for the map ``u0 -> u_N``."""
    p = jnp.asarray(P0)
    step = _step(p)
    grid = _grid()
    faces = tuple(jnp.asarray(m) for m in grid.face_weights())
    u0 = _initial()

    def run(u):
        def body(carry, k):
            u, phi = carry
            u, phi, _ = step(u, phi, k * DT)
            return (u, phi), None

        (u, _), _ = adjoint.rollout(body, (u, jnp.zeros(grid.shape)), nsteps)
        return u

    rng = np.random.default_rng(10 + nsteps)
    v = tuple(m * jnp.asarray(rng.standard_normal(grid.shape)) for m in faces)
    w = tuple(m * jnp.asarray(rng.standard_normal(grid.shape)) for m in faces)
    _, jv = jax.jit(lambda u, t: jax.jvp(run, (u,), (t,)))(u0, v)
    _, vjp = jax.vjp(jax.jit(run), u0)
    (jtw,) = vjp(w)
    a = sum(float(ops.fixed_sum(x * y)) for x, y in zip(w, jv))
    b = sum(float(ops.fixed_sum(x * y)) for x, y in zip(jtw, v))
    assert abs(a - b) <= 1e-8 * max(abs(a), abs(b)), (a, b)


def test_gradient_converges_with_the_solver_tolerance():
    """Gradients at CG tolerances 1e-6, 1e-8, 1e-10 against 1e-13: the error falls with the tolerance and
    is at most 1e-6 at the default 1e-10."""
    p = jnp.asarray(P0)
    ref = np.asarray(jax.jit(jax.grad(lambda q: objective(q, 10, tol=1e-13)))(p))
    errs = []
    for tol in (1e-6, 1e-8, 1e-10):
        g = np.asarray(jax.jit(jax.grad(lambda q: objective(q, 10, tol=tol)))(p))
        errs.append(float(np.max(np.abs(g - ref)) / np.max(np.abs(ref))))
    assert errs[0] > errs[1] > errs[2] or errs[2] < 1e-12, errs
    assert errs[2] <= 1e-6, errs


def test_checkpointing_variants_give_the_same_gradient():
    p = jnp.asarray(P0)
    plain = np.asarray(jax.jit(jax.grad(lambda q: objective(q, 12, checkpoint=False)))(p))
    for segment in (None, 4):
        g = np.asarray(jax.jit(jax.grad(lambda q: objective(q, 12, segment=segment)))(p))
        assert np.max(np.abs(g - plain)) <= 1e-12 * np.max(np.abs(plain)), (segment, g, plain)


def _fixed_geometry():
    grid = _grid()
    imm = bdim.measure(grid, lambda q: _disc(0.12)(q, (0.5, 0.5)),
                       lambda q: (jnp.zeros_like(q[0]), jnp.zeros_like(q[0])))
    return grid, imm


def _fixed_body_objective(a, nsteps, pre, segment=None):
    """The channel with the cylinder at rest (fixed geometry), inflow amplitude ``a``; window energy.
    ``pre``: ``"mg"`` (every step builds the hierarchy) or a reusable preconditioner built outside."""
    grid, imm = _fixed_geometry()
    step = boundary.make_bounded_immersed_step(grid, NU, DT, _bc(), inflow_factor=lambda t: a, tol=1e-12,
                                               poisson=adjoint.solve_weighted_diff)
    win = _window()

    def body(carry, k):
        u, phi = carry
        u, phi, _ = step(u, phi, imm, pre, k * DT)
        return (u, phi), _energy(u, win)

    u0 = _initial()
    _, e = adjoint.rollout(body, (u0, jnp.zeros(grid.shape)), nsteps, segment=segment)
    return jnp.mean(e)


def test_reusable_preconditioner_gives_the_same_value_and_gradient():
    """A hierarchy built once, outside the traced function, from the fixed geometry: the same value and
    gradient as the hierarchy every step builds, with per-step and with segmented checkpoints."""
    grid, imm = _fixed_geometry()
    pre = adjoint.reusable_preconditioner(boundary.poisson_weights(imm, grid), grid.h, periodic=grid.periodic)
    a = jnp.asarray(1.0)
    v0, g0 = jax.jit(jax.value_and_grad(lambda x: _fixed_body_objective(x, 12, "mg")))(a)
    for segment in (None, 4):
        v1, g1 = jax.jit(jax.value_and_grad(lambda x: _fixed_body_objective(x, 12, pre, segment)))(a)
        assert abs(float(v1) - float(v0)) <= 1e-13 * abs(float(v0))
        assert abs(float(g1) - float(g0)) <= 1e-11 * abs(float(g0)), (segment, float(g0), float(g1))


def test_rollout_segments_need_a_multiple():
    with pytest.raises(ValueError):
        adjoint.rollout(lambda c, k: (c, None), jnp.zeros(2), 10, segment=3)


# ----------------------------------------------------------------------------- forces

def forces(p, nsteps, ownership="smooth", poisson=adjoint.solve_weighted_diff):
    """The force of the fluid on the cylinder at every step (``prescribed_rigid.hydrodynamic_force``)."""
    step = _step(p, poisson, ownership=ownership)
    body = _body(p)
    u0 = _initial()

    def stepper(carry, k):
        u, phi = carry
        u, phi, out = step(u, phi, k * DT)
        f = hydrodynamic_force(out["impulse"], body.velocity(k * DT), body.velocity((k + 1) * DT), out["mass"], DT)
        return (u, phi), f[:2]

    _, f = adjoint.rollout(stepper, (u0, jnp.zeros(u0[0].shape)), nsteps)
    return f


def force_objective(p, nsteps):
    """Mean drag plus 0.3 times the mean lift over the steps."""
    f = forces(p, nsteps)
    return jnp.mean(f[:, 0]) + 0.3 * jnp.mean(f[:, 1])


def test_smooth_ownership_gives_the_masked_force():
    """The impulse vanishes outside the body's band, so the smooth weights read the force of the masks."""
    p = jnp.asarray(P0)
    a = np.asarray(jax.jit(lambda q: forces(q, 10, "mask", None))(p))
    b = np.asarray(jax.jit(lambda q: forces(q, 10, "smooth", None))(p))
    assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(a)), np.max(np.abs(a - b))


@pytest.mark.parametrize("nsteps", [1, 10, 100])
def test_force_taylor(nsteps):
    """Drag and lift: the gradient in the inflow amplitude, the radius, the heave amplitude and the rotation
    rate passes the Taylor test (second order over at least two decades) and central differences."""
    f = jax.jit(lambda q: force_objective(q, nsteps))
    p = jnp.asarray(P0)
    grad = np.asarray(jax.jit(jax.grad(lambda q: force_objective(q, nsteps)))(p))
    for i in range(4):
        d = jnp.zeros(4).at[i].set(SCALE[i])
        g_dot = float(grad[i] * SCALE[i])
        j0, rem, fd = _taylor(f, g_dot, p, d, EPS)
        orders = _orders(rem, EPS, FLOOR * abs(j0))
        assert _second_order_run(orders) >= 2, (NAMES[i], orders, rem)
        assert min(fd) <= 1e-6, (NAMES[i], fd)


# ----------------------------------------------------------------------------- pressure

def pressure_drop(p, nsteps):
    """Mean over the steps of the step pressure (``out["pressure"]``) upstream minus downstream of the cylinder.

    The potential is determined up to a constant per live region; the forward run lets that constant drift
    with the parameters, and the derivative rule projects it out. Objectives read the pressure through
    differences (or through the gradient), which do not see the constant."""
    step = _step(p)
    grid = _grid()
    ia = (grid.ghost[0] + 6, grid.ghost[1] + 12)     # x = 0.27, y = 0.52
    ib = (grid.ghost[0] + 30, grid.ghost[1] + 12)    # x = 1.27
    u0 = _initial()

    def stepper(carry, k):
        u, phi = carry
        u, phi, out = step(u, phi, k * DT)
        return (u, phi), out["pressure"][ia] - out["pressure"][ib]

    _, dp = adjoint.rollout(stepper, (u0, jnp.zeros(grid.shape)), nsteps)
    return jnp.mean(dp)


def test_pressure_difference_taylor():
    """A pressure difference between two points: Taylor second order and central differences, 10 steps, in the
    inflow amplitude, the radius and the heave amplitude. (Along the rotation rate the decade orders of this
    objective are 1.7, 2.2, 2.3, 2.0 before the floor: with QUICK the large perturbations are not asymptotic.)"""
    f = jax.jit(lambda q: pressure_drop(q, 10))
    p = jnp.asarray(P0)
    grad = np.asarray(jax.jit(jax.grad(lambda q: pressure_drop(q, 10)))(p))
    for i in range(3):
        d = jnp.zeros(4).at[i].set(SCALE[i])
        g_dot = float(grad[i] * SCALE[i])
        j0, rem, fd = _taylor(f, g_dot, p, d, EPS)
        orders = _orders(rem, EPS, FLOOR * abs(j0))
        assert _second_order_run(orders) >= 2, (NAMES[i], orders, rem)
        assert min(fd) <= 1e-6, (NAMES[i], fd)


# ----------------------------------------------------------------------------- free rigid body

def _free_disc(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.sqrt(dx * dx + dy * dy + 1e-300)
    return r - cylinder_added_mass_2d.R, (dx / r, dy / r)


def free_body_objective(q, nsteps, poisson=adjoint.solve_weighted_diff, tol=1e-12, maxiter=500, convection=None):
    """A free cylinder (density ratio 0.5) in a closed circular cavity (B14's geometry, 32 x 32 cells), pushed
    by the external force ``q[0] (1, 0.3)``, started with the velocity ``(q[1], q[2])``; the Schur-coupled
    step. Objective: the final centre ``x + 2 y`` plus the mean of the body's velocity components."""
    grid = Grid((32, 32), cylinder_added_mass_2d.BOX / 32)
    body = RigidBody(_free_disc, 0.5, (q[0] * cylinder_added_mass_2d.FORCE, 0.3 * q[0] * cylinder_added_mass_2d.FORCE, 0.0 * q[0]))
    step = make_coupled_step(grid, cylinder_added_mass_2d.NU, 0.01, body, Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity), tol=tol,
                             maxiter=maxiter, poisson=poisson, convection=convection)
    zeros = jnp.zeros(grid.shape)
    v0 = jnp.stack([q[1], q[2], 0.0 * q[1]])
    state = ((zeros, zeros), zeros, (jnp.asarray(cylinder_added_mass_2d.CENTRE[0]), jnp.asarray(cylinder_added_mass_2d.CENTRE[1])), v0, v0)

    def stepper(carry, k):
        carry = step(carry)
        return carry, carry[3]

    final, qs = adjoint.rollout(stepper, state, nsteps)
    xc = final[2]
    return xc[0] + 2.0 * xc[1] + jnp.mean(qs)


Q0 = np.array([1.0, 0.05, -0.02])


def test_free_body_forward_matches_the_plain_step():
    """The differentiable solve runs the stacked solves as ``vmap`` of one solve: the same run to rounding."""
    q = jnp.asarray(Q0)
    a = float(jax.jit(lambda q: free_body_objective(q, 10, poisson=None))(q))
    b = float(jax.jit(lambda q: free_body_objective(q, 10))(q))
    assert abs(a - b) <= 1e-12 * abs(a), (a, b)


@pytest.mark.parametrize("nsteps", [1, 10])
def test_free_body_taylor(nsteps):
    """Free FSI: the gradient in the external force and the initial velocity of the body passes the Taylor test
    (second order over at least two decades) and central differences, with central convection.

    The fluid starts at rest, so many advecting velocities cross zero, where the upwind-biased schemes (QUICK,
    the default) switch side: their flux is continuous there but its derivative jumps, and the Taylor remainder
    of this case with QUICK has kinks (one at e = 2.4e-4 along the initial x velocity, a jump of the derivative
    of about 1.2e-7 of it); central convection is smooth."""
    f = jax.jit(lambda q: free_body_objective(q, nsteps, convection="central"))
    q = jnp.asarray(Q0)
    grad = np.asarray(jax.jit(jax.grad(lambda q: free_body_objective(q, nsteps, convection="central")))(q))
    scale = (100.0, 10.0, 10.0)   # e = 1 is a large change: the remainders must stand above the round-off of J
    for i in range(3):
        d = jnp.zeros(3).at[i].set(scale[i])
        g_dot = float(grad[i] * scale[i])
        j0, rem, fd = _taylor(f, g_dot, q, d, EPS)
        # J holds the body's position (about 7.5); its round-off is 1e-16 of J, so the floor is 1e-15 |J|
        orders = _orders(rem, EPS, 0.1 * FLOOR * abs(j0))
        assert _second_order_run(orders) >= 2, (i, orders, rem)
        assert min(fd) <= 1e-6, (i, fd)


def test_free_body_gradient_with_quick_matches_central_differences():
    """The default scheme (QUICK) in the same free-body case: the gradient agrees with central differences."""
    f = jax.jit(lambda q: free_body_objective(q, 10))
    q = jnp.asarray(Q0)
    grad = np.asarray(jax.jit(jax.grad(lambda q: free_body_objective(q, 10)))(q))
    for i, sc in enumerate((10.0, 1.0, 1.0)):
        d = jnp.zeros(3).at[i].set(sc)
        _, _, fd = _taylor(f, float(grad[i] * sc), q, d, EPS)
        assert min(fd) <= 1e-6, (i, fd)


# ----------------------------------------------------------------------------- hinged body

def hinged_objective(a, nsteps, poisson=adjoint.solve_weighted_diff, convection="central"):
    """A disc of radius 0.12 on an arm of 0.25 from a hinge at (0.8, 0.75), free to swing (density ratio 1.3), in
    the channel of 48 x 24 cells with the inflow amplitude ``a``; ``hinged.make_hinged_step``. Objective: the
    final angle plus the mean angular velocity."""
    grid = _grid()
    hinge, arm = (0.8, 0.75), 0.25

    def sdf(points, angle):
        xc = (hinge[0] + arm * jnp.sin(angle), hinge[1] - arm * jnp.cos(angle))
        return _disc(0.12)(points, xc)

    step = make_hinged_step(grid, NU, DT, [Hinge(sdf, hinge, None, 1.3)], bc=_bc(), tol=1e-12,
                            inflow_factor=lambda t: a, convection=convection, poisson=poisson)
    state = initial_state(grid, [0.0], _initial())

    def stepper(carry, k):
        # the step returns its CG counts as int64 under x64; the scan needs the carry's own types
        new = jax.tree_util.tree_map(lambda x, old: jnp.asarray(x).astype(jnp.asarray(old).dtype), step(carry), carry)
        return new, new[3][0]

    final, omega = adjoint.rollout(stepper, state, nsteps)
    return final[2][0] + jnp.mean(omega)


def test_hinged_forward_matches_the_plain_step():
    a = jnp.asarray(1.0)
    x = float(jax.jit(lambda a: hinged_objective(a, 10, poisson=None))(a))
    y = float(jax.jit(lambda a: hinged_objective(a, 10))(a))
    assert abs(x - y) <= 1e-12 * abs(x), (x, y)


def test_hinged_taylor_10_steps():
    """The hinged step: the gradient in the inflow amplitude passes the Taylor test and central differences."""
    f = jax.jit(lambda a: hinged_objective(a, 10))
    a = jnp.asarray(1.0)
    g = float(jax.jit(jax.grad(lambda a: hinged_objective(a, 10)))(a))
    j0, rem, fd = _taylor(f, g, a, jnp.asarray(1.0), EPS)
    orders = _orders(rem, EPS, FLOOR * abs(j0))
    assert _second_order_run(orders) >= 2, (orders, rem)
    assert min(fd) <= 1e-6, fd


# ----------------------------------------------------------------------------- deforming body (3D)

def _deforming_parts():
    """K4's eel at 16 cells per length (built outside traced functions: the setup measures on the host)."""
    from fluidcraft.cases.common import eel_setup_3d
    from fluidcraft.ref.free_body import DeformingBody

    gait, t0, frac, yaw = eel_setup_3d.STARTS[1]
    s = eel_setup_3d.setup(gait, 16)
    grid = s["grid"]
    return {"grid": grid, "dt": s["dt"], "nu": eel_setup_3d.NU, "t0": t0, "yaw": yaw,
            "xc": tuple(float(f * b) for f, b in zip(frac, s["box"])),
            "body": DeformingBody(s["measure"], 1.0, (0.0,) * 4, sigma=True, weak_link=eel_setup_3d.WEAK),
            "base": tuple(np.asarray(c) for c in eel_setup_3d.flow_3d(grid)),
            "weight": [np.sin(2.0 * np.asarray(grid.faces(d)[1])) for d in range(3)]}


def deforming_objective(a, nsteps, parts, which="coupling", poisson=adjoint.solve_weighted_diff):
    """One self-propelled 3D swimmer in the flow ``a`` times K4's start flow, through the deforming-body path of
    ``free_body.make_coupled_step`` or ``school.make_school_step``. Objective: a weighted field energy plus the
    body's x position."""
    from fluidcraft.ref import school3d

    grid, dt = parts["grid"], parts["dt"]
    xc = tuple(jnp.asarray(c) for c in parts["xc"])
    u0 = tuple(a * jnp.asarray(c) for c in parts["base"])
    zero = jnp.zeros(grid.shape)
    if which == "school":
        step = school3d.make_school_step(grid, parts["nu"], dt, [parts["body"]], tol=1e-11, maxiter=500,
                                       poisson=poisson)
        st = (u0, zero, (xc,), jnp.zeros(4), jnp.zeros(4), (jnp.asarray(parts["yaw"]),), jnp.asarray(parts["t0"]))
    else:
        step = make_coupled_step(grid, parts["nu"], dt, parts["body"], None, tol=1e-11, maxiter=500, poisson=poisson)
        st = (u0, zero, xc, jnp.zeros(4), jnp.zeros(4), jnp.asarray(parts["yaw"]), jnp.asarray(parts["t0"]))
    for _ in range(nsteps):
        out = step(st)
        st = out[0] if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict) else out
    x = st[2][0][0] if which == "school" else st[2][0]
    return grid.h ** 3 * sum(ops.fixed_sum(jnp.asarray(w) * c * c) for w, c in zip(parts["weight"], st[0])) + x


@pytest.mark.parametrize("which", ["coupling", "school"])
def test_deforming_body_gradient(which):
    """3D deforming body, 3 steps: the gradient in the flow amplitude is finite (the body moves, so the geometry
    derivative reaches the tips, where the width and height profiles have square roots of zero) and agrees with
    central differences to 2.1e-6 (bound 1e-5)."""
    parts = _deforming_parts()
    f = jax.jit(lambda a: deforming_objective(a, 3, parts, which))
    a = jnp.asarray(1.0)
    g = float(jax.jit(jax.grad(lambda a: deforming_objective(a, 3, parts, which)))(a))
    assert np.isfinite(g)
    best = min(abs((float(f(a + e)) - float(f(a - e))) / (2.0 * e) - g) / abs(g) for e in (1e-2, 1e-3, 1e-4, 1e-5))
    assert best <= 1e-5, best


# ----------------------------------------------------------------------------- temperature

def _heat_parts():
    grid = _grid()
    bc = ((heat.Side("dirichlet", 1.0), heat.Side("outflow")), (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
    th = heat.coefficients(grid, bc, kf=0.01)
    return grid, bc, th


def heat_objective(q, nsteps, parts, wrap=adjoint.differentiable_solver, poisson=adjoint.solve_weighted_diff):
    """Flow and temperature: ``q = (a, b)``, the inflow amplitude and the amplitude of the initial
    temperature bump; the objective is the mean square temperature under a Gaussian weight at the end.
    ``parts = _heat_parts()``, made outside the traced function (the coefficients must be concrete)."""
    grid, bc, th = parts
    flow = _step(jnp.asarray([q[0], P0[1], 0.0, 0.0]), poisson)
    temp = heat.make_step(grid, bc, th, DT, wrap_solver=wrap)
    x, y = grid.centres()
    t0 = q[1] * jnp.asarray(np.exp(-((x - 0.3) ** 2 + (y - 0.5) ** 2) / 0.02))
    weight = jnp.asarray(np.exp(-((x - 0.5) ** 2) / 0.05) * np.asarray(th.free))

    def body(carry, k):
        u, phi, t = carry
        u2, phi2, _ = flow(u, phi, k * DT)
        t2, _ = temp(t, u, u2, k * DT)
        return (u2, phi2, t2), None

    u0 = _initial()
    (_, _, t), _ = adjoint.rollout(body, (u0, jnp.zeros(grid.shape), t0), nsteps)
    return ops.fixed_sum(weight * t * t) / ops.fixed_sum(weight)


def test_heat_forward_is_unchanged():
    q = jnp.asarray([1.0, 0.5])
    parts = _heat_parts()
    a = jax.jit(lambda q: heat_objective(q, 5, parts, wrap=None, poisson=None))(q)
    b = jax.jit(lambda q: heat_objective(q, 5, parts))(q)
    assert float(a) == float(b)


def test_heat_taylor_10_steps():
    parts = _heat_parts()
    f = jax.jit(lambda q: heat_objective(q, 10, parts))
    q = jnp.asarray([1.0, 0.5])
    grad = np.asarray(jax.jit(jax.grad(lambda q: heat_objective(q, 10, parts)))(q))
    for i in range(2):
        d = jnp.zeros(2).at[i].set(1.0)
        j0, rem, fd = _taylor(f, float(grad[i]), q, d, EPS)
        orders = _orders(rem, EPS, FLOOR * abs(j0))
        assert _second_order_run(orders) >= 2, (i, orders, rem)
        assert min(fd) <= 1e-6, (i, fd)


def test_differentiable_solver_has_the_solver_attributes():
    grid, bc, th = _heat_parts()
    step = heat.make_step(grid, bc, th, DT, wrap_solver=adjoint.differentiable_solver)
    plain = heat.make_step(grid, bc, th, DT)
    assert np.array_equal(np.asarray(step.solve.live), np.asarray(plain.solve.live))
