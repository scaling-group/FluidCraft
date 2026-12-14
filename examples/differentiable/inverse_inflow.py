"""Inverse problem driven by the gradient of the whole step: recover an inflow profile from wake probes.

A channel of height 1 and length 2 with no-slip walls, a convective outflow and a fixed cylinder of
radius 0.1 at (0.5, 0.45) (off the centre line), nu = 0.005 (Re 40 on the diameter for a unit
velocity scale), on the 2D projection-BDIM reference step (``fluidcraft.ref.boundary``) with the
differentiable Poisson solve (``fluidcraft.ref.adjoint``). The inflow is

    U(0, y) = sum_k theta_k sin(k pi y),  k = 1 .. 4,

switched on at t = 0 on a fluid at rest. The data are both velocity components at a grid of probes
behind the cylinder, sampled every ``--every`` steps over ``--steps`` steps, from a run with the
coefficients ``theta*``. Starting from ``theta0 = (1, 0, 0, 0)``, BFGS (dense, four unknowns) minimises the
normalised squared misfit, with the gradient from one reverse pass through all the steps (per-step
checkpointing). The history goes to ``<out>/inverse_inflow.json``; ``--plot <json>`` draws the
figure from it (matplotlib only; no JAX needed).

    python examples/differentiable/inverse_inflow.py --out <folder>
    python examples/differentiable/inverse_inflow.py --plot <folder>/inverse_inflow.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

THETA_TRUE = (1.0, 0.3, 0.2, -0.1)
THETA_START = (1.0, 0.0, 0.0, 0.0)


def build(nx: int, ny: int, steps: int, every: int):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from fluidcraft.ref import adjoint, bdim, boundary
    from fluidcraft.ref.boundary import Side
    from fluidcraft.ref.grid import Grid

    h = 1.0 / ny
    grid = Grid.bounded((nx, ny), h, align=8)
    nu, dt = 0.005, 0.25 * h
    modes = tuple((lambda k: (lambda q: (np.sin(k * np.pi * q[1]), np.zeros_like(q[1]))))(k) for k in range(1, 5))
    bc = ((Side("inflow", modes), Side("outflow", speed=0.6)), (Side("wall"), Side("wall")))
    centre, radius = (0.5, 0.45), 0.1

    def sdf(points):
        dx, dy = points[0] - centre[0], points[1] - centre[1]
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - radius, (dx / rs, dy / rs)

    imm = bdim.measure(grid, sdf, lambda p: (np.zeros_like(p[0]), np.zeros_like(p[0])))
    fill = boundary.make_fill(grid, bc)
    # probes: cell centres on an 8 x 6 lattice behind the cylinder; face values averaged to the centre
    px = np.linspace(0.9, 1.8, 8)
    py = np.linspace(0.15, 0.85, 6)
    ix = np.rint(px / h - 0.5).astype(int) + grid.ghost[0]
    iy = np.rint(py / h - 0.5).astype(int) + grid.ghost[1]
    I, J = np.meshgrid(ix, iy, indexing="ij")

    def probe(u):
        ux = 0.5 * (u[0][I, J] + u[0][I + 1, J])
        uy = 0.5 * (u[1][I, J] + u[1][I, J + 1])
        return jnp.stack([ux, uy])

    def run(theta):
        step = boundary.make_bounded_immersed_step(grid, nu, dt, bc, inflow_factor=lambda t: theta,
                                                   poisson=adjoint.solve_weighted_diff)
        u0 = fill((jnp.zeros(grid.shape), jnp.zeros(grid.shape)), theta)

        def body(carry, k):
            u, phi = carry
            u, phi, _ = step(u, phi, imm, "mg", k * dt)
            return (u, phi), probe(u)

        (u, _), samples = adjoint.rollout(body, (u0, jnp.zeros(grid.shape)), steps)
        return u, samples[every - 1::every]

    data = jax.jit(lambda th: run(th)[1])(jnp.asarray(THETA_TRUE))
    scale = float(jnp.sum(data * data))

    def misfit(theta):
        _, samples = run(theta)
        r = samples - data
        return jnp.sum(r * r) / scale

    value_and_grad = jax.jit(jax.value_and_grad(misfit))
    final_field = jax.jit(lambda th: run(th)[0])
    info = {"grid": [nx, ny], "h": h, "nu": nu, "dt": dt, "steps": steps, "every": every,
            "probes": [px.tolist(), py.tolist()], "cylinder": {"centre": centre, "radius": radius},
            "theta_true": list(THETA_TRUE), "theta_start": list(THETA_START)}
    return value_and_grad, final_field, grid, info


def bfgs(fun, x0, maxiter: int, gtol: float = 1e-14):
    """Dense BFGS with a backtracking (Armijo) line search; ``fun(x) -> (value, gradient)``.

    The inverse Hessian is scaled after the first step (Nocedal & Wright, eq. 6.20) and updated only
    when the curvature condition holds. Returns ``(x, value, iterations, message)``; ``callback``
    bookkeeping is left to ``fun``'s caller.
    """
    x = np.asarray(x0, dtype=np.float64)
    f, g = fun(x)
    hinv = np.eye(x.size)
    path = [(x.copy(), f)]
    message = "maxiter reached"
    for it in range(maxiter):
        if np.linalg.norm(g) <= gtol:
            message = "gradient below gtol"
            break
        p = -hinv @ g
        if g @ p >= 0.0:
            hinv, p = np.eye(x.size), -g
        step = 1.0
        while True:
            x_new = x + step * p
            f_new, g_new = fun(x_new)
            if f_new <= f + 1e-4 * step * (g @ p) or step < 1e-12:
                break
            step *= 0.5
        if step < 1e-12 and f_new > f:
            message = "line search failed"
            break
        s_vec, y_vec = x_new - x, g_new - g
        sy = s_vec @ y_vec
        if sy > 1e-300:
            if it == 0:
                hinv = (sy / (y_vec @ y_vec)) * np.eye(x.size)
            rho = 1.0 / sy
            v = np.eye(x.size) - rho * np.outer(s_vec, y_vec)
            hinv = v @ hinv @ v.T + rho * np.outer(s_vec, s_vec)
        x, f, g = x_new, f_new, g_new
        path.append((x.copy(), f))
        if f == 0.0:
            message = "objective zero"
            break
    return x, f, path, message


def solve(args) -> dict:
    import jax.numpy as jnp

    value_and_grad, final_field, grid, info = build(args.nx, args.ny, args.steps, args.every)
    evals = []

    def fun(theta):
        t = time.perf_counter()
        v, g = value_and_grad(jnp.asarray(theta))
        v, g = float(v), np.asarray(g, dtype=np.float64)
        evals.append({"theta": list(map(float, theta)), "J": v, "grad": g.tolist(),
                      "seconds": time.perf_counter() - t})
        print(f"eval {len(evals):3d}  J {v:.6e}  |g| {np.linalg.norm(g):.3e}  theta {np.round(theta, 8)}",
              flush=True)
        return v, g

    theta, value, path, message = bfgs(fun, np.asarray(THETA_START), args.maxiter)
    iterations = [{"theta": list(map(float, x)), "J": float(f)} for x, f in path]
    res = type("Result", (), {"x": theta, "fun": value, "message": message, "nit": len(path) - 1,
                              "nfev": len(evals)})
    theta = np.asarray(res.x)
    out = dict(info)
    out.update({"evals": evals, "iterations": iterations, "theta_final": theta.tolist(),
                "theta_error": float(np.max(np.abs(theta - np.asarray(THETA_TRUE)))),
                "J_start": evals[0]["J"], "J_final": float(res.fun), "message": str(res.message),
                "nit": int(res.nit), "nfev": int(res.nfev)})
    # the final fields of the target, the start and the result, for the figure
    for name, th in (("field_true", THETA_TRUE), ("field_start", THETA_START), ("field_final", theta)):
        u = final_field(jnp.asarray(th))
        sl = grid.interior
        out[name] = [np.asarray(u[0])[sl].tolist(), np.asarray(u[1])[sl].tolist()]
    return out


def plot(path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(Path(path).read_text())
    its = res["iterations"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 0.8, 1.6]})
    ax = axes[0]
    ax.semilogy([i for i in range(len(its))], [it["J"] for it in its], "o-", color="#1f4e79", ms=3, lw=1.0)
    ax.set_xlabel("BFGS iteration")
    ax.set_ylabel("misfit J / J(data)")
    ax.set_title("a  objective", loc="left", fontsize=9)
    ax.grid(True, which="major", lw=0.3)
    ax = axes[1]
    y = np.linspace(0.0, 1.0, 201)

    def profile(theta):
        return sum(t * np.sin((k + 1) * np.pi * y) for k, t in enumerate(theta))

    ax.plot(profile(res["theta_start"]), y, color="0.6", lw=1.0, label="start")
    ax.plot(profile(res["theta_true"]), y, color="k", lw=2.4, label="true")
    ax.plot(profile(res["theta_final"]), y, "--", color="#c0392b", lw=1.2, label="recovered")
    ax.set_xlabel("inflow U(0, y)")
    ax.set_ylabel("y")
    ax.set_title("b  inflow profile", loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="center left")
    ax = axes[2]
    ux, uy = (np.asarray(c) for c in res["field_true"])
    h = res["h"]
    # vorticity at the cell corners from the face velocities (interior)
    w = (uy[1:, :] - uy[:-1, :])[:, 1:] / h - (ux[:, 1:] - ux[:, :-1])[1:, :] / h
    nx, ny = w.shape
    lim = np.percentile(np.abs(w), 99)
    ax.imshow(w.T, origin="lower", extent=(h, nx * h + h, h, ny * h + h), cmap="RdBu_r", vmin=-lim, vmax=lim,
              interpolation="nearest")
    c, r = res["cylinder"]["centre"], res["cylinder"]["radius"]
    ax.add_patch(plt.Circle(c, r, color="0.3"))
    px, py = np.meshgrid(*res["probes"], indexing="ij")
    ax.plot(px.ravel(), py.ravel(), ".", color="k", ms=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"c  vorticity at t = {res['steps'] * res['dt']:.2f}, probes", loc="left", fontsize=9)
    for a in axes:
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
    out = Path(path).with_suffix(".png")
    fig.savefig(out, dpi=200)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--nx", type=int, default=96)
    parser.add_argument("--ny", type=int, default=48)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--every", type=int, default=16)
    parser.add_argument("--maxiter", type=int, default=40)
    parser.add_argument("--plot", type=Path, default=None, help="draw the figure from a result file and stop")
    args = parser.parse_args()
    if args.plot is not None:
        print(plot(args.plot))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    res = solve(args)
    res["wall_seconds"] = time.perf_counter() - t
    path = args.out / "inverse_inflow.json"
    path.write_text(json.dumps(res))
    print(f"J {res['J_start']:.3e} -> {res['J_final']:.3e} in {res['nit']} iterations ({res['nfev']} gradients); "
          f"max |theta - theta*| = {res['theta_error']:.3e}; {path}")


if __name__ == "__main__":
    main()
