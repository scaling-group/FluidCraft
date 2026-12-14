"""Control inputs of the reference steps: values the caller sets for one step, held over that step.

A step of a moving body takes ``control=None`` (the default: the step is unchanged, bit for bit) or a dict of
named values for this step. The values may be traced (inside ``jax.jit``, ``jax.vmap``, ``jax.grad``), so one
compiled step serves every control and a gradient can be taken with respect to a whole sequence of controls
(:func:`fluidcraft.ref.adjoint.controlled_rollout`). The names each step takes:

=====================================  ===========================================================================
step                                   keys
=====================================  ===========================================================================
``boundary.make_bounded_immersed_step``  keyword ``inflow`` (and the existing ``imm``, ``force``)
``prescribed_rigid.make_prescribed_step``    ``position``, ``velocity``, ``orientation`` (the body's pose and generalized
                                       velocity at the end of the step, in place of ``position(t + dt)`` ...),
                                       ``inflow``
``hinged.make_hinged_step``            ``torque`` (one per body, added to ``Hinge.torque``), ``inflow``
``free_body.make_coupled_step``         ``force`` (the generalized force of the body, added to ``body.force``),
                                       ``inflow`` (rigid body on a bounded grid), ``gait`` (deforming body: the
                                       rate of its gait state, the state's ``t``)
``heat.make_step``, ``make_stages``    ``source`` (a heat source per volume, scalar or cell field, added to
                                       ``th.source``)
=====================================  ===========================================================================

``inflow`` scales the velocities of the inflow sides in place of ``inflow_factor``: a scalar holds the factor over
the step (a change from the factor the state was filled with is then a jump at the start of the step), a pair
``(g_start, g_end)`` takes ``g_start`` for the start of the step and ``g_end`` for its end, as ``inflow_factor(t)``
and ``inflow_factor(t + dt)``, so a controller that passes its previous and its new factor changes the inflow
linearly over the step. A force or torque is over ``rho_f``, as the body's own, and acts in both stages of the step.
Shapes are checked: a torque has one entry per hinged body, a force one per generalized mode.
"""

from __future__ import annotations

import jax.numpy as jnp


def take(control, allowed: tuple, where: str) -> dict:
    """The control dict of one step, checked against the names ``allowed`` (``{}`` for ``None``)."""
    if control is None:
        return {}
    if not isinstance(control, dict):
        raise TypeError(f"{where}: control must be a dict of named values, got {type(control).__name__}")
    unknown = sorted(set(control) - set(allowed))
    if unknown:
        raise ValueError(f"{where}: unknown control {unknown}; this step takes {list(allowed)}")
    return {k: v for k, v in control.items() if v is not None}


def vector(value, n: int, name: str, where: str):
    """``value`` as an array of shape ``(n,)``; any other shape is refused (no silent broadcast)."""
    a = jnp.asarray(value)
    if a.shape != (int(n),):
        raise ValueError(f"{where}: control {name!r} needs shape ({int(n)},), got {a.shape}")
    return a


def inflow(value, where: str):
    """``(now, new)``, the inflow factors at the start and at the end of the step, from a scalar (held) or a pair."""
    a = jnp.asarray(value)
    if a.shape == ():
        return a, a
    if a.shape == (2,):
        return a[0], a[1]
    raise ValueError(f"{where}: control 'inflow' is a scalar or a pair (start, end), got shape {a.shape}")
