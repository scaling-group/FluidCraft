"""Gradient-based design on the reference layer: parameters, the preconditioner of a body at rest, an optimiser.

The derivatives come from the adjoint of the steps (:mod:`fluidcraft.ref.adjoint`, ``poisson=solve_weighted_diff``);
this module only connects the parts a design needs:

* :func:`parameters`: the parameters a geometry program declares ``DIFFERENTIABLE`` (or any chosen numeric ones) as
  one vector ``x``, with ``unpack(x)`` giving the program's full parameter dict (traced entries) and the bounds the
  program declares;
* :func:`resting_body`: the program's body at rest as a :class:`fluidcraft.ref.prescribed_rigid.PrescribedBody` (the
  program places the body itself, so the pose is the origin);
* :func:`fixed_preconditioner`: the multigrid preconditioner of a geometry that does not change during the loop of
  steps, built once per evaluation of the objective from the weights with the gradient stopped. A preconditioner
  sets how fast CG converges, not what it converges to, and the implicit adjoint of the Poisson solve differentiates
  the operator alone, so value and gradient are those of the solve with the hierarchy built in every step (to the
  CG tolerance) at the cost of one hierarchy instead of one per step. A body that moves rebuilds it per step.
* :func:`minimise`: ``scipy.optimize.minimize`` on the compiled value and gradient, with the history of every
  evaluation.

Objectives are written with the steps' own read-outs (the force of :mod:`fluidcraft.ref.prescribed_rigid`, probe
velocities, a temperature field, a swimmer's velocity) over :func:`fluidcraft.ref.adjoint.rollout`; see
``docs/differentiability.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import adjoint
from .boundary import poisson_weights
from .prescribed_rigid import PrescribedBody


@dataclass(frozen=True)
class Parameters:
    """Named parameters as one vector: ``x0``, ``bounds`` (one ``(low, high)`` per entry, ``None`` for no bound),
    ``unpack(x) -> params`` (the full dict, the named entries taken from ``x``) and ``labels`` (one per entry)."""

    names: tuple
    sizes: tuple
    base: dict
    x0: np.ndarray
    bounds: tuple
    labels: tuple

    def unpack(self, x) -> dict:
        out = dict(self.base)
        i = 0
        for name, size in zip(self.names, self.sizes):
            if size == 0:
                out[name] = x[i]
                i += 1
            else:
                out[name] = tuple(x[i + k] for k in range(size))
                i += size
        return out


def parameters(program, params: dict, names=None) -> Parameters:
    """The parameters ``names`` (default: the program's ``DIFFERENTIABLE`` list) of ``params`` as one vector.

    ``program`` is a :class:`fluidcraft.geometry.program.Program` (its declared minimum and maximum become the bounds;
    a name it does not declare differentiable is refused) or ``None`` for a plain dict of numbers (no bounds)."""
    names = tuple(program.differentiable if names is None and program is not None else (names or ()))
    if not names:
        raise ValueError("no parameters to design")
    if len(set(names)) != len(names):
        raise ValueError(f"a parameter named twice: {names}")
    if program is not None:
        bad = [n for n in names if n not in program.differentiable]
        if bad:
            raise ValueError(f"{program.name}: {bad} are not declared DIFFERENTIABLE ({list(program.differentiable)})")
    x0, sizes, bounds, labels = [], [], [], []
    for name in names:
        value = params[name]
        spec = None if program is None else program.params[name]
        lo = None if spec is None or spec.min is None else float(spec.min)
        hi = None if spec is None or spec.max is None else float(spec.max)
        if np.ndim(value) > 1:
            raise ValueError(f"{name}: a number or a point (one coordinate per entry), got shape {np.shape(value)}")
        if np.ndim(value) == 0:
            x0.append(float(value))
            sizes.append(0)
            bounds.append((lo, hi))
            labels.append(name)
        else:
            vals = [float(v) for v in value]
            x0.extend(vals)
            sizes.append(len(vals))
            bounds.extend([(lo, hi)] * len(vals))
            labels.extend(f"{name}[{k}]" for k in range(len(vals)))
    return Parameters(names, tuple(sizes), dict(params), np.asarray(x0, dtype=np.float64), tuple(bounds),
                      tuple(labels))


def resting_body(program, params: dict) -> PrescribedBody:
    """The body of a geometry program at rest (the program places it): ``sdf(points, xc)`` with ``xc`` the origin."""
    if program.dim != 2 and program.dim != 3:
        raise ValueError(f"{program.name}: a body of dimension 2 or 3")
    n = program.dim

    def sdf(points, xc):
        return program.sdf(tuple(p - c for p, c in zip(points, xc)), params)

    def position(t):
        return tuple(jnp.zeros_like(jnp.asarray(t, dtype=jnp.float64)) for _ in range(n))

    def velocity(t):
        return jnp.zeros(3 if n == 2 else 6) * t

    return PrescribedBody(sdf, position, velocity)


def fixed_preconditioner(step, grid, t=0.0):
    """The preconditioner of the geometry of a prescribed step at time ``t`` with the gradient stopped, for a body
    that does not move: pass it as the step's ``precond`` in every step of one evaluation of the objective."""
    imm = step.geometry(jnp.asarray(t, dtype=jnp.float64))[0]
    mu = jax.tree_util.tree_map(jax.lax.stop_gradient, poisson_weights(imm, grid))
    return adjoint.reusable_preconditioner(mu, grid.h, periodic=grid.periodic)


def minimise(objective, x0, bounds=None, method: str = "L-BFGS-B", maxiter: int = 50, tol=None) -> dict:
    """Minimise ``objective(x) -> scalar`` (traceable) from ``x0`` with its compiled value and gradient.

    ``method`` and ``tol`` go to ``scipy.optimize.minimize``; ``bounds`` one ``(low, high)`` per entry (``None``: no
    bound). Returns ``x``, ``value``, ``success``, ``message``, the number of evaluations and the ``history`` of every
    evaluation (``x``, value, gradient norm). A trial point where the value
    or the gradient is not finite counts as an infinite value (the line search steps back); at the start point it is
    an error."""
    from scipy.optimize import minimize

    value_and_grad = jax.jit(jax.value_and_grad(objective))
    history = []

    def fun(x):
        v, g = value_and_grad(jnp.asarray(x, dtype=jnp.float64))
        g = np.asarray(g, dtype=np.float64)
        rec = {"x": [float(a) for a in x], "value": float(v), "grad_norm": float(np.linalg.norm(g))}
        history.append(rec)
        if not (math.isfinite(rec["value"]) and np.all(np.isfinite(g))):
            if len(history) == 1:
                raise FloatingPointError(f"objective or gradient not finite at the start x = {rec['x']}")
            return math.inf, np.zeros_like(g)
        return rec["value"], g

    if bounds is not None and all(lo is None and hi is None for lo, hi in bounds):
        bounds = None
    res = minimize(fun, np.asarray(x0, dtype=np.float64), jac=True, method=method, bounds=bounds, tol=tol,
                   options={"maxiter": int(maxiter)})
    return {"x": np.asarray(res.x), "value": float(res.fun), "success": bool(res.success), "message": str(res.message),
            "evaluations": len(history), "history": history}
