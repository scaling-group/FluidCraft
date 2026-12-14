"""Shape design driven by the gradient of the whole step: the body of least mean drag at a given area.

A body in a uniform stream (inflow U = 1 at x = 0, convective outflow at x = 2, free-slip walls at y = 0
and y = 1), centred at (0.6, 0.5), on the bounded projection-BDIM reference step with the differentiable
Poisson solve (``fluidcraft.ref.adjoint``) and the smooth force readout of ``fluidcraft.ref.prescribed_rigid``
(``ownership="smooth"``). Its outline is

    rho(theta) = R0 (1 + sum_k a_k cos(k theta)),  k = 2 .. 5,   a_k = A_k tanh(z_k),

symmetric about the stream direction, with R0 chosen so that the area is that of the circle of radius
R = 0.1 for every shape: pi R0^2 (1 + sum_k a_k^2 / 2) = pi R^2. Re = U 2R / nu = 40. The objective is
the drag coefficient C_D = 2 F_x / (rho U^2 2R), averaged over 2 <= t <= 3 of a start from uniform flow;
BFGS on z from the circle (z = 0), with the gradient from one reverse pass through all the steps.

The result is checked by independent forward runs (the plain step, no differentiable parts) of the circle
and of the final shape on the design grid and on a grid twice as fine. ``--plot <json>`` draws the
figure (matplotlib only).

    python examples/differentiable/shape_drag.py --out <folder>
    python examples/differentiable/shape_drag.py --plot <folder>/shape_drag.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

AMPLITUDE = (0.6, 0.15, 0.1, 0.06)         # A_k for k = 2, 3, 4, 5
MODES = (2, 3, 4, 5)
RADIUS, CENTRE, NU = 0.1, (0.6, 0.5), 0.005
T_END, T_AVG = 3.0, 2.0


def coefficients(z):
    """``(R0, a)`` of the outline for the design variables ``z`` (works for numpy and jax arrays)."""
    import jax.numpy as jnp

    a = jnp.asarray(AMPLITUDE) * jnp.tanh(z)
    r0 = RADIUS / jnp.sqrt(1.0 + 0.5 * jnp.sum(a * a))
    return r0, a


def outline(z, theta):
    r0, a = coefficients(z)
    import jax.numpy as jnp

    rho = r0 * (1.0 + sum(a[i] * jnp.cos(k * theta) for i, k in enumerate(MODES)))
    drho = r0 * sum(-k * a[i] * jnp.sin(k * theta) for i, k in enumerate(MODES))
    return rho, drho


def make_sdf(z):
    """Signed distance (first order at the outline) and normal of the body ``z``."""
    import jax.numpy as jnp

    def sdf(points, xc):
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        r = jnp.sqrt(dx * dx + dy * dy + 1e-24)
        theta = jnp.arctan2(dy, dx)
        rho, drho = outline(z, theta)
        # F = r - rho(theta); grad F = e_r - (rho' / r) e_theta; distance F / |grad F| taken with rho for r
        er, et = (dx / r, dy / r), (-dy / r, dx / r)
        gx, gy = er[0] - drho / r * et[0], er[1] - drho / r * et[1]
        g = jnp.sqrt(gx * gx + gy * gy)
        dist = (r - rho) / jnp.sqrt(1.0 + (drho / rho) ** 2)
        return dist, (gx / g, gy / g)

    return sdf


def setup(ny: int):
    from fluidcraft.ref.boundary import Side
    from fluidcraft.ref.grid import Grid

    h = 1.0 / ny
    grid = Grid.bounded((2 * ny, ny), h, align=8)
    dt = min(0.25 * h, 0.1 * h * h / NU)
    steps = int(round(T_END / dt))
    first = int(round(T_AVG / dt))
    bc = ((Side("inflow", lambda q: (np.ones_like(q[1]), np.zeros_like(q[1]))), Side("outflow", speed=1.0)),
          (Side("slip"), Side("slip")))
    return grid, dt, steps, first, bc


def drag_history(z, ny: int, differentiable: bool, checkpoint: bool = True):
    """``(C_D, C_L)`` per step of the body ``z`` on the grid with ``ny`` cells across."""
    import jax.numpy as jnp

    from fluidcraft.ref import adjoint, boundary
    from fluidcraft.ref.prescribed_rigid import PrescribedBody, make_prescribed_step

    grid, dt, steps, _, bc = setup(ny)
    body = PrescribedBody(make_sdf(z), position=lambda t: (jnp.asarray(CENTRE[0]), jnp.asarray(CENTRE[1])),
                          velocity=lambda t: jnp.zeros(3) * t)
    options = {"poisson": adjoint.solve_weighted_diff, "ownership": "smooth"} if differentiable else {}
    step = make_prescribed_step(grid, NU, dt, bc, body, **options)
    u0 = boundary.make_fill(grid, bc)((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
    scale = 2.0 / (2.0 * RADIUS)                      # C = 2 F / (rho U^2 2R), U = rho = 1

    def stepper(carry, k):
        u, phi = carry
        u, phi, out = step(u, phi, k * dt)
        force = -out["impulse"] / dt                 # the body is at rest: no inertia term
        return (u, phi), scale * force[:2]

    if differentiable:
        _, c = adjoint.rollout(stepper, (u0, jnp.zeros(grid.shape)), steps, checkpoint=checkpoint)
    else:
        import jax

        _, c = jax.lax.scan(stepper, (u0, jnp.zeros(grid.shape)), jnp.arange(steps))
    return c


def mean_drag(z, ny: int, differentiable: bool = True):
    _, _, _, first, _ = setup(ny)
    return drag_history(z, ny, differentiable)[first:, 0].mean()


def load_bfgs():
    path = Path(__file__).resolve().parent / "inverse_inflow.py"
    spec = importlib.util.spec_from_file_location("diff_inverse_inflow", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.bfgs


def solve(args) -> dict:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    value_and_grad = jax.jit(jax.value_and_grad(lambda z: mean_drag(z, args.ny)))
    evals = []

    def fun(z):
        t = time.perf_counter()
        v, g = value_and_grad(jnp.asarray(z))
        v, g = float(v), np.asarray(g, dtype=np.float64)
        evals.append({"z": list(map(float, z)), "CD": v, "grad": g.tolist(), "seconds": time.perf_counter() - t})
        print(f"eval {len(evals):3d}  CD {v:.8f}  |g| {np.linalg.norm(g):.3e}  z {np.round(z, 5)}", flush=True)
        return v, g

    z, value, path, message = load_bfgs()(fun, np.zeros(len(MODES)), args.maxiter, gtol=args.gtol)
    r0, a = coefficients(jnp.asarray(z))
    out = {"grid": [2 * args.ny, args.ny], "nu": NU, "radius": RADIUS, "centre": CENTRE, "t_end": T_END,
           "t_avg": T_AVG, "modes": MODES, "amplitude": AMPLITUDE, "evals": evals,
           "iterations": [{"z": list(map(float, x)), "CD": float(f)} for x, f in path],
           "z_final": list(map(float, z)), "a_final": [float(v) for v in a], "R0_final": float(r0),
           "CD_start": evals[0]["CD"], "CD_final": float(value), "message": message, "nfev": len(evals)}
    out.update(check_runs(z, args.ny))
    return out


def check_runs(z, ny0: int) -> dict:
    """Independent forward runs of the plain step (no differentiable parts): circle and shape ``z`` on the grids
    with ``ny0`` and ``2 ny0`` cells across, mean coefficients over the window ``T_AVG <= t <= T_END``."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    check = {}
    for ny in (ny0, 2 * ny0):
        hist = jax.jit(lambda zz, ny=ny: drag_history(zz, ny, differentiable=False))
        first = setup(ny)[3]
        for name, zz in (("circle", np.zeros(len(MODES))), ("final", np.asarray(z))):
            t = time.perf_counter()
            c = np.asarray(hist(jnp.asarray(zz)))
            check[f"{name}_ny{ny}"] = {"CD_mean": float(c[first:, 0].mean()), "CL_mean": float(c[first:, 1].mean()),
                                       "CD_last": float(c[-1, 0]), "steps": int(c.shape[0]),
                                       "seconds": time.perf_counter() - t,
                                       "CD_history": c[::max(1, c.shape[0] // 400), 0].tolist()}
            print(name, ny, check[f"{name}_ny{ny}"]["CD_mean"], flush=True)
    out = {"check": check, "t_end": T_END, "t_avg": T_AVG}
    for ny in (ny0, 2 * ny0):
        c0, c1 = check[f"circle_ny{ny}"]["CD_mean"], check[f"final_ny{ny}"]["CD_mean"]
        out[f"reduction_ny{ny}"] = 1.0 - c1 / c0
    return out


def plot(path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(Path(path).read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    ax = axes[0]
    its = res["iterations"]
    ax.plot(range(len(its)), [it["CD"] for it in its], "o-", color="#1f4e79", ms=3, lw=1.0)
    ax.set_xlabel("BFGS iteration")
    ax.set_ylabel("mean $C_D$, design grid")
    ax.set_title("a  objective", loc="left", fontsize=9)
    ax.grid(True, lw=0.3)
    ax = axes[1]
    theta = np.linspace(0.0, 2.0 * np.pi, 400)

    def shape(z):
        a = np.asarray(res["amplitude"]) * np.tanh(np.asarray(z))
        r0 = res["radius"] / np.sqrt(1.0 + 0.5 * np.sum(a * a))
        rho = r0 * (1.0 + sum(a[i] * np.cos(k * theta) for i, k in enumerate(res["modes"])))
        return rho * np.cos(theta), rho * np.sin(theta)

    ax.plot(*shape(np.zeros(len(res["modes"]))), color="0.6", lw=1.0, label="circle")
    ax.fill(*shape(res["z_final"]), color="#1f4e79", alpha=0.25, lw=0)
    ax.plot(*shape(res["z_final"]), color="#1f4e79", lw=1.4, label="design")
    ax.annotate("", xy=(-0.11, 0.13), xytext=(-0.17, 0.13), arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.text(-0.17, 0.145, "flow", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-0.18, 0.18)
    ax.set_ylim(-0.12, 0.17)
    ax.set_title("b  outline at equal area", loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax = axes[2]
    ny = res["grid"][1]
    labels, circle, final = [], [], []
    for n in (ny, 2 * ny):
        labels.append(f"{2 * n} x {n}")
        circle.append(res["check"][f"circle_ny{n}"]["CD_mean"])
        final.append(res["check"][f"final_ny{n}"]["CD_mean"])
    x = np.arange(len(labels))
    ax.bar(x - 0.18, circle, 0.34, color="0.7", label="circle")
    ax.bar(x + 0.18, final, 0.34, color="#1f4e79", label="design")
    for i in range(len(labels)):
        ax.text(x[i] + 0.18, final[i], f"-{100 * (1 - final[i] / circle[i]):.1f}%", ha="center", va="bottom",
                fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("mean $C_D$, plain forward run")
    ax.set_title("c  check on two grids", loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_ylim(0.0, 1.25 * max(circle))
    for a in axes:
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
    out = Path(path).with_suffix(".png")
    fig.savefig(out, dpi=200)
    return out


def main() -> None:
    global T_END, T_AVG, AMPLITUDE
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--maxiter", type=int, default=25)
    parser.add_argument("--gtol", type=float, default=1e-7)
    parser.add_argument("--amplitude", type=float, nargs=4, default=list(AMPLITUDE),
                        help="the bounds A_k of the mode amplitudes, k = 2 .. 5")
    parser.add_argument("--t-end", type=float, default=T_END)
    parser.add_argument("--t-avg", type=float, default=T_AVG, help="start of the averaging window")
    parser.add_argument("--plot", type=Path, default=None, help="draw the figure from a result file and stop")
    parser.add_argument("--check", type=Path, default=None,
                        help="only the independent forward runs of the design in this result file, with the given "
                             "--t-end and --t-avg (written to <out>/shape_check.json)")
    args = parser.parse_args()
    T_END, T_AVG, AMPLITUDE = args.t_end, args.t_avg, tuple(args.amplitude)
    if args.plot is not None:
        print(plot(args.plot))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check is not None:
        done = json.loads(Path(args.check).read_text())
        AMPLITUDE = tuple(done["amplitude"])
        ny0 = int(done["grid"][1])
        res = check_runs(done["z_final"], ny0)
        res.update({"design": Path(args.check).name, "z_final": done["z_final"], "amplitude": AMPLITUDE})
        path = args.out / "shape_check.json"
        path.write_text(json.dumps(res))
        print(f"reduction {100 * res[f'reduction_ny{ny0}']:.2f}% (design grid), "
              f"{100 * res[f'reduction_ny{2 * ny0}']:.2f}% (twice as fine); {path}")
        return
    t = time.perf_counter()
    res = solve(args)
    res["wall_seconds"] = time.perf_counter() - t
    path = args.out / "shape_drag.json"
    path.write_text(json.dumps(res))
    print(f"C_D {res['CD_start']:.6f} -> {res['CD_final']:.6f} ({res['nfev']} gradients); plain runs: "
          f"reduction {100 * res[f'reduction_ny{args.ny}']:.2f}% on the design grid, "
          f"{100 * res[f'reduction_ny{2 * args.ny}']:.2f}% on the finer grid; {path}")


if __name__ == "__main__":
    main()
