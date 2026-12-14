"""HM: manufactured solutions of the temperature equation.

(a) ``space``: periodic box of side 2 pi, the steady cellular velocity of the
    stream function ``cos x cos y`` (differenced at the cell corners, so it is
    discretely divergence-free), a given unsteady temperature and its analytic
    source; ``dt`` proportional to ``h``. Explicit and implicit conduction,
    three face schemes.
(b) ``time``: one grid, ``dt`` halved three times; the order from the
    differences of consecutive solutions (the spatial error cancels).
(c) ``walls``: the unit square with given temperature on the two sides in x
    and given heat flux on the two sides in y; a steady solution of the
    conduction with a source, by one linear solve.
(d) ``box3``: (a) in three dimensions (the cellular flow in x and y, a uniform
    velocity in z).
(e) ``steady``: a state in which convection and conduction balance exactly on
    the grid (the source is the discrete residual of a given field, so that
    field is a discrete steady state); steps of several sizes, far beyond the
    explicit conduction limit, must leave it where it is.

Criteria (written before any run): (a) L2 order of the central and the QUICK
scheme at least 1.8 on the last two grid pairs, L1 order of the limited
scheme at least 1.8; (b) order in time at least 1.8, explicit and implicit;
(c) L2 and maximum order at least 1.8 on the last two pairs; (d) L2 order at
least 1.8 on the last pair; (e) after 20 steps the largest change of the
balanced state is at most 1e-9 of its range, for every step size and scheme.
"""

from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import heat
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import heat_runs

TWO_PI = 2.0 * np.pi
SPEED = 1.0
KF = 0.01
T_END = 1.0
COURANT = 0.25
SCHEMES = ("central", "quick", "quick_limited")
W3 = 0.5      # the uniform velocity in z of the 3D case


def exact(points, t):
    """The manufactured temperature (any number of dimensions; the third enters as a factor)."""
    x, y = points[0], points[1]
    f = jnp.sin(x - 0.7 * t) * jnp.cos(2.0 * y + 0.3) + 0.5 * jnp.cos(2.0 * x + y + t)
    if len(points) == 3:
        f = f * (1.0 + 0.5 * jnp.sin(points[2] + 0.2 * t))
    return f


def velocity_exact(points):
    x, y = points[0], points[1]
    u = (-SPEED * jnp.cos(x) * jnp.sin(y), SPEED * jnp.sin(x) * jnp.cos(y))
    return u if len(points) == 2 else u + (jnp.full_like(x, W3),)


def source(points, t, kf: float):
    """``dT/dt + u . grad T - k lap T`` of :func:`exact`, by automatic differentiation at the points."""
    def total(*p):
        return jnp.sum(exact(p, t))

    grads = jax.grad(total, argnums=tuple(range(len(points))))(*points)
    lap = 0.0
    for d in range(len(points)):
        lap = lap + jax.grad(lambda *p, d=d: jnp.sum(jax.grad(total, argnums=d)(*p)), argnums=d)(*points)
    dtime = jax.jvp(lambda s: exact(points, s), (jnp.asarray(t, dtype=points[0].dtype),),
                    (jnp.ones((), dtype=points[0].dtype),))[1]
    u = velocity_exact(points)
    return dtime + sum(a * b for a, b in zip(u, grads)) - kf * lap


def cellular(grid: Grid):
    """Face velocities from the stream function at the cell corners (and a uniform third component)."""
    idx = [np.arange(n) * grid.h for n in grid.shape[:2]]
    psi = SPEED * np.cos(idx[0])[:, None] * np.cos(idx[1])[None, :]
    ux = (np.roll(psi, -1, axis=1) - psi) / grid.h
    uy = -(np.roll(psi, -1, axis=0) - psi) / grid.h
    if grid.ndim == 2:
        return jnp.asarray(ux), jnp.asarray(uy)
    shape = grid.shape
    return (jnp.asarray(np.broadcast_to(ux[:, :, None], shape).copy()),
            jnp.asarray(np.broadcast_to(uy[:, :, None], shape).copy()), jnp.full(shape, W3))


def run_box(n: int, scheme: str, conduction: str, steps: int | None = None, ndim: int = 2,
            tol: float = 1e-11) -> dict:
    """The periodic case on ``n`` cells per side to ``T_END``; ``steps`` defaults to the Courant number."""
    grid = Grid.periodic_box(n, ndim, length=TWO_PI)
    if steps is None:
        steps = int(np.ceil(T_END / (COURANT * grid.h / SPEED)))
    dt = T_END / steps
    th = heat.coefficients(grid, kf=KF)
    points = tuple(jnp.asarray(p) for p in grid.centres())
    step = heat.make_step(grid, None, th, dt, scheme, conduction=conduction, tol=tol,
                          source_time=lambda t: source(points, t, KF))
    u = cellular(grid)
    t, _, lo, hi, iters = heat_runs.march(step, steps)(exact(points, 0.0), u, u, 0.0, dt)
    want = np.asarray(exact(points, T_END))
    got = np.asarray(t)
    row = {"n": n, "ndim": ndim, "scheme": scheme, "conduction": conduction, "steps": steps, "dt": dt,
           "courant": dt * SPEED / grid.h, "fourier": KF * dt / grid.h**2, "tol": tol,
           "cg_max": int(iters), "finite": bool(np.all(np.isfinite(got))), **heat_runs.norms(got - want)}
    return row, got


def wall_exact(points):
    x, y = points
    return np.cos(2.0 * x + 0.4) * np.exp(0.7 * y) + 0.5 * x * y


def run_walls(n: int, kf: float = 0.3) -> dict:
    """Steady conduction on the unit square: temperature given at x = 0, 1, heat flux at y = 0, 1."""
    grid = Grid.bounded((n, n), 1.0 / n)

    def dy(p):          # dT/dy of the exact solution
        return 0.7 * np.cos(2.0 * p[0] + 0.4) * np.exp(0.7 * p[1]) + 0.5 * p[0]

    bc = ((heat.Side("dirichlet", wall_exact), heat.Side("dirichlet", wall_exact)),
          (heat.Side("flux", lambda p: -kf * dy(p)), heat.Side("flux", lambda p: kf * dy(p))))
    x, y = grid.centres()
    lap = (-4.0 + 0.49) * np.cos(2.0 * x + 0.4) * np.exp(0.7 * y)
    th = heat.coefficients(grid, bc, kf=kf, source=-kf * lap)
    t, iters, rel = heat.solve_steady(grid, bc, th, tol=1e-12)
    inside = np.asarray(th.free)
    got, want = np.asarray(t), wall_exact((x, y))
    row = {"n": n, "cg": int(iters), "residual": float(rel), **heat_runs.norms((got - want)[inside])}
    return row


def steady(n: int = 64, kf: float = 1.0, steps: int = 20, log=None) -> dict:
    """A discrete balance of convection and conduction under the implicit step at several step sizes.

    The field is :func:`exact` at time zero, the velocity the cellular flow; the
    source is minus the discrete rate ``-D(u T^) + D(k G T)`` of that field, so
    the field is a steady state of the discrete equation. ``fourier`` is
    ``k dt / h^2``; the explicit conduction limit is 0.25.
    """
    grid = Grid.periodic_box(n, 2, length=TWO_PI)
    points = tuple(jnp.asarray(p) for p in grid.centres())
    t0 = exact(points, 0.0)
    u = cellular(grid)
    span = float(t0.max() - t0.min())
    rows = []
    for scheme in SCHEMES:
        plain = heat.coefficients(grid, kf=kf)
        op = heat.make_operators(grid, None, plain, scheme)
        balance = -(op["explicit"](t0, u) + op["conduct"](t0))
        th = heat.coefficients(grid, kf=kf, source=np.asarray(balance))
        for courant in (0.25, 0.5):
            dt = courant * grid.h / SPEED
            step = heat.make_step(grid, None, th, dt, scheme, conduction="implicit", tol=1e-13)
            t, _, _, _, iters = heat_runs.march(step, steps)(t0, u, u, 0.0, dt)
            change = float(jnp.max(jnp.abs(t - t0))) / span
            rows.append({"n": n, "scheme": scheme, "courant": courant, "fourier": kf * dt / grid.h**2,
                         "steps": steps, "relative_change": change, "cg_max": int(iters),
                         "source_max": float(jnp.max(jnp.abs(balance)))})
            if log is not None:
                log(f"hm steady {scheme} C={courant} Fo={rows[-1]['fourier']:.2f}: change {change:.2e} cg {int(iters)}")
    worst = max(r["relative_change"] for r in rows)
    return {"rows": rows, "verdict": {"worst_relative_change": worst, "limit": 1e-9,
                                      "passed": bool(worst <= 1e-9)}}
