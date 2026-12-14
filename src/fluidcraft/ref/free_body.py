"""Strong coupling of one free rigid body: a Schur complement on its rigid degrees of freedom.

The generalized velocity is ``q = (V, Omega)``: 3 components in 2D
``(V_x, V_y, Omega_z)``, 6 in 3D. The rigid modes ``e_k`` are unit velocity
fields on the faces (translations and rotations ``a x (x - x_c)``), masked to
the faces the body owns.

Within one stage the field after mixing and the weighted projection is
affine in ``q``:

    u(q) = u(q*) + sum_k (q - q*)_k du_k,   du_k = w_k - mu0 G phi_k,
    w_k = mix_linear(e_k),   D(mu0 G phi_k) = D w_k.

The body and its share of the field conserve momentum (generalized, discrete):

    (s - 1) M (q - q_n) / dt + Q / dt = F_ext / rho_f,     s = rho_s / rho_f,

with ``M_jk = <e_j, (1 - mu0) e_k>`` the discrete mass matrix and ``Q`` the
generalized impulse the body gives the field over the step,

    Q_j = <e_j, mixing impulse> + <own * D(mu0 e_j_rigid), phi>.

The pressure part is exact by summation by parts, ``<e, -mu0 G phi> =
<D(mu0 e), phi>``, and ``D(mu0 e)`` vanishes outside the BDIM bands, so
restricting it to the cells the body owns attributes the pressure impulse
without picking up other walls. Solving the small linear system for ``q``
makes the added mass implicit for any density ratio.

A :class:`DeformingBody` (a swimmer, :mod:`fluidcraft.ref.swimmer2d`) adds a
prescribed deformation velocity ``u_def`` to the rigid modes. It is made free
of ``(1 - mu0)``-weighted momentum on the grid, so the body still carries
the momentum ``M q``, and its divergence enters the projection as
``sigma = (1 - mu0) D u_def`` (Gazzola et al. 2011). The Schur complement
stays on the rigid modes (:func:`_make_deforming_step`).

Two options of the rigid step, both off by default:
a :class:`Mount` ties the body to an anchor by a linear spring and damper,
taken implicitly in the same small system, and locks degrees of freedom; ``bc``
runs the step on a bounded grid with the domain conditions of
:mod:`fluidcraft.ref.boundary` (inflow, convective outflow, slip or no-slip sides).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import ops
from .bdim import Immersion, immersion, kern0, mix, with_body
from .bdim import divergence_source
from .boundary import _momentum_parts, convection_for
from .control import inflow as control_inflow
from .control import take, vector
from .grid import Grid
from .multigrid import make_vcycle_stack
from .poisson import (dead_cells, solve_weighted, solve_weighted_batched, solve_weighted_stack,
                      weighted_operator_stack)
from .stepper import CORRECTORS, make_rhs


def _levi_civita(i: int, j: int, k: int) -> int:
    return (i - j) * (j - k) * (k - i) // 2


def rigid_modes(face_points, xc, period=None):
    """Unit rigid velocity fields: translations, then rotations about x_c.

    ``period`` (one entry per direction, ``None`` where bounded) takes the
    lever arms as the nearest periodic image, so that a body may cross a
    periodic boundary. Each component of a rotation varies only across its
    own direction, so the jump of the image half a period away is invisible
    to the divergence.
    """
    n = len(face_points)
    rel = [tuple(face_points[d][e] - xc[e] for e in range(n)) for d in range(n)]
    if period is not None:
        rel = [tuple(r if p is None else r - p * jnp.round(r / p) for r, p in zip(row, period))
               for row in rel]
    modes = []
    for a in range(n):
        modes.append(tuple(jnp.ones_like(rel[d][0]) if d == a else jnp.zeros_like(rel[d][0])
                           for d in range(n)))
    if n == 2:
        modes.append((-rel[0][1], rel[1][0]))
    else:
        for a in range(3):
            # (e_a x r)_d = eps_{d a c} r_c; the d == a component is identically zero.
            modes.append(tuple(sum((_levi_civita(d, a, c) * rel[d][c] for c in range(3)),
                                   jnp.zeros_like(rel[d][0]))
                               for d in range(3)))
    return modes


@dataclass(frozen=True)
class RigidBody:
    """A free rigid body. ``sdf(points, xc) -> (d, normal)`` with ``d > 0`` in the fluid.

    ``weak_link`` (default 0: off) pins weakly linked live cells as
    :class:`DeformingBody` does (opt-in, K3 preparation): a reused influence
    function leaves a small divergence on such a cell, and the next
    projection answers it with a potential of order ``1 / mu0``.

    ``oriented`` (default off: the body above, operation for operation) is
    for a body that is not a circle or a sphere: the signed distance is then
    ``sdf(points, xc, orientation)`` and the state carries the orientation
    (:func:`initial_extra`), advanced with the angular velocity by
    :meth:`advance` as the centre is with the translational one (stage 1 at
    the orientation of ``t_n``, stage 2 at the forward-Euler prediction, the
    step ends with the trapezoidal rule). ``xc`` is the point the rotations
    turn about and need not be the centroid: with the translations locked by
    a :class:`Mount` it is a hinge, and the mass matrix of the stage is the
    inertia about it. In 2D the orientation is the angle about e_z; a body
    with another representation overrides :meth:`advance`.
    """

    sdf: Callable
    density_ratio: float      # rho_s / rho_f
    force: tuple              # generalized external force (per unit depth in 2D), over rho_f
    weak_link: float = 0.0
    oriented: bool = False

    def advance(self, orientation, omega, dt):
        """Orientation after ``dt`` at the angular velocity ``omega`` (2D: the angle about e_z)."""
        return orientation + dt * omega[-1]


@dataclass(frozen=True)
class Walls:
    """Fixed or prescribed immersed walls."""

    sdf: Callable             # points -> (d, normal)
    velocity: Callable        # points -> velocity components


@dataclass(frozen=True)
class Gravity:
    """Weight minus buoyancy of a rigid body, ``(rho_s - rho_f) V g``, an option of the rigid step.

    The step carries no gravity in the fluid: for a fluid of uniform density
    its weight only adds the hydrostatic pressure ``rho_f g . x``, and the
    potential of the projection is the dynamic part. The hydrostatic pressure
    acts on the body as the buoyancy ``-rho_f V g``, so it joins the body's
    weight ``rho_s V g`` on the body side. Over ``rho_f`` the generalized
    force is ``(s - 1) V g`` on the translations (``s = rho_s / rho_f``), added
    to ``RigidBody.force`` in every stage.

    ``acceleration`` is ``g``, one entry per direction (lab frame).
    ``volume`` is ``V``: a number (the exact volume of the body, so that the
    driving force is exact and the hydrodynamics carry the whole
    discretization error), or ``None`` for the discrete volume the coupling
    gives the body's inertia, the stage's mass matrix ``M``: the force is then
    ``(s - 1) M[:, :n] g``, whose rotation rows are the torque of the
    discrete centroid's offset from ``xc``.
    """

    acceleration: tuple
    volume: float | None = None


@dataclass(frozen=True)
class Mount:
    """An elastic mounting of a rigid body, an option of the rigid step (default: none).

    A linear spring and a linear damper tie the centre to ``anchor``, one pair
    per direction (lab frame), and degrees of freedom can be locked:

        F_k = -stiffness_k (x_k - anchor_k) - damping_k V_k.

    ``stiffness`` and ``damping`` are over ``rho_f`` (per unit depth in 2D),
    as ``RigidBody.force``; rotations carry neither. ``free`` has one entry
    per generalized degree of freedom (``(V_x, V_y, Omega_z)`` in 2D, 6 in
    3D; ``None``: all free). A locked degree of freedom keeps the velocity the
    state holds (zero for a body that starts at rest), its influence function
    is not solved and it is left out of the Schur system, whose rows and
    columns are the free ones; the impulse of every mode is still measured,
    so the force on a locked direction is reported.

    The mounting force enters the Schur system of both stages at the middle
    of the step, implicit in the velocity ``q_end`` the stage ends with:

        x_mid = x_n + dt (q_n + q_end) / 4,    V_mid = (q_n + q_end) / 2,

    so the system gains ``stiffness dt / 4 + damping / 2`` on its diagonal.
    With the position update of the step, ``x_(n+1) = x_n + dt (q_n +
    q_(n+1)) / 2``, this is the trapezoidal rule for the body's oscillator:
    stable for any stiffness and any body mass, zero included (the added mass
    is already implicit), and without numerical damping.
    """

    stiffness: tuple
    damping: tuple
    anchor: tuple
    free: tuple | None = None


@dataclass(frozen=True)
class AngleStop:
    """Limits of the orientation of a hinged rigid body, an option of the rigid step (default: none).

    For an oriented 2D body with a :class:`Mount` whose rotation is free: the
    angle stays within ``lower <= angle <= upper`` (``None``: no limit on that
    side). The stop is a one-sided constraint in the small system of each
    stage. The free solution is taken first; if it would carry the angle past
    a limit within the step, the row of the rotation is replaced by the
    velocity that keeps it there and the other free rows are solved with it:

    * stage 1 ends with the angular velocity ``(limit - angle_n) / dt`` (it
      reaches the limit; zero for a body resting on it);
    * stage 2, tested on the angle of the trapezoidal rule, ends the step with
      the angular velocity zero and the angle on the limit.

    The torque the stop exerts over the step (over ``rho_f``; the residual of
    the replaced row of stage 2, so that ``s M (q_(n+1) - q_n) / dt = fluid
    force + external force + stop``) and the side it acts on (-1 lower, +1
    upper, 0 free) are kept in the state entry (``initial_extra(...,
    stop=True)``: ``"stop"`` and ``"stop_side"``). The body leaves the stop
    in the first step whose free solution moves away from it, which is the
    step in which that torque would change sign. Landing is inelastic and of
    first order in ``dt`` (the step that reaches the limit ends at rest).
    """

    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class DeformingBody:
    """A free body with a prescribed deformation: rigid modes about its centre plus ``u_def``.

    ``measure(xc, orientation, t)`` returns a :class:`fluidcraft.ref.bdim.Sample`
    for the grid: the signed distance (``d > 0`` in the fluid) and normal on
    the faces, the face component of the deformation velocity ``u_def`` (lab
    frame, without the motion of the body frame), and the distance at the
    cell centres (:func:`fluidcraft.ref.swimmer2d.make_measure`). ``sigma`` puts the
    divergence of the deformation, ``(1 - mu0) D u_def``, into the projection
    (Gazzola et al. 2011); without it the band is projected divergence-free.

    ``weak_link`` pins the live cells that reach the fluid only through faces
    with ``mu0`` below it: their faces get ``mu0 = mu1 = 0``, so they become
    dead cells holding the body velocity (with ``mu1`` left, a rotation mode
    would not be divergence-free there and the influence problems would be
    incompatible). Without ``sigma`` a live cell at the
    inner edge of the band (``mu0`` down to 1e-15 there, the cubic tail of
    ``kern0``) must cancel the body's divergence through such weights alone:
    its potential grows like ``1 / mu0`` and the system is singular in double
    precision; with ``sigma`` its right-hand side scales with ``mu0``. Zeroing
    the weak faces alone is worse: it cuts off small live pockets whose
    Poisson problem is incompatible. Connectivity is grown from the cells
    with ``mu0 >= 1/2`` at the centre, a few cells per call. 1e-6 is about the
    innermost 1% of the band (``kern0(-1 + x) ~ 0.82 x^3``).
    """

    measure: Callable
    density_ratio: float      # rho_s / rho_f
    force: tuple              # generalized external force over rho_f
    sigma: bool = True
    weak_link: float = 0.0

    def advance(self, orientation, omega, dt):
        """Orientation after ``dt`` at the frame's angular velocity ``omega`` (yaw angle about e_z)."""
        return orientation + dt * omega[-1]


def _dot(a, b, vol):
    # fixed-order sums: the impulses feed the Schur solve, so they must not depend on XLA's tiling
    return vol * sum(ops.fixed_sum(x * y) for x, y in zip(a, b))


def momentum_free(udef, modes, weight, vol):
    """Remove from ``udef`` the rigid motion with its generalized momentum ``<e_j, weight u_def>``.

    ``modes`` are the rigid modes ``e_k`` on the faces, ``weight`` is
    ``1 - mu0`` per direction. With the mass matrix
    ``M_jk = <e_j, weight e_k>`` and ``P_j = <e_j, weight u_def>`` the result
    is ``u_def - sum_k c_k e_k`` with ``M c = P``, so its momentum and angular
    momentum about the centre of the modes vanish. Returns
    ``(u_def - c . e, c, M)``.
    """
    m = len(modes)
    mass = jnp.stack([jnp.stack([_dot(modes[j], tuple(w * c for w, c in zip(weight, modes[k])), vol)
                                 for k in range(m)]) for j in range(m)])
    p = jnp.stack([_dot(modes[j], tuple(w * c for w, c in zip(weight, udef)), vol) for j in range(m)])
    c = jnp.linalg.solve(mass, p)
    out = tuple(udef[d] - sum(c[k] * modes[k][d] for k in range(m)) for d in range(len(udef)))
    return out, c, mass


# --------------------------------------------------------------------------- influence policies (R2)

@dataclass(frozen=True)
class InfluencePolicy:
    """How the stages obtain the influence functions of the rigid modes (review R2; opt-in).

    The default of :func:`make_coupled_step` (``influence=None``) solves them
    with the pressure in one batched CG in every stage. With an ``InfluencePolicy``
    the state gains an entry (:func:`initial_extra`) that stores the last
    stage's functions per unit stage coefficient, and

    * ``stage1``, ``stage2``: stage 1 (2) of step ``k`` solves them by CG when
      ``k % stage1 == 0`` (``k % stage2 == 0``); ``1`` in every step, ``0``
      never. Stage 2 sits at the predicted position of the step's end, so
      functions solved there differ from those of the next step's stage 1 by
      O(dt^2) in the geometry; stage-1 functions reused in stage 2 by O(dt);
    * ``initial``: ``"solve"`` makes stage 1 of the first step solve whatever
      ``stage1`` says (there is nothing to reuse yet); ``"policy"`` follows it;
    * a stage that does not solve them starts from the stored functions
      (``warm``) or from zero (``warm=False``) and applies ``cycles`` V-cycle
      corrections ``x <- x + V(b - A x)`` with the hierarchy of its own
      pressure solve (``cycles=0``: the stored functions as they are);
    * ``report``: the relative residual of functions that were not solved is
      reported in place of a CG residual (one operator application per column);
    * ``predict``: stage 1 linearizes about ``2 q_n - q_(n-1)`` instead of
      ``q_n``. The stage is affine in the body velocity, so with solved
      functions the result does not depend on this point; with reused ones
      the error enters as ``dv_k r_k`` and ``dv = q_1 - v*`` drops from
      O(dt) to O(dt^2) (stage 2 already linearizes about ``2 q_1 - q_n``).

    The pressure is always solved by CG to ``tol``. A function that is not a
    solution, ``A phi_k = b_k - r_k``, leaves the divergence ``dv_k r_k`` in
    the field, which the next projection removes, and the added mass ``d_imp``
    built from it is off by as much; the impulses stay consistent with the
    field, so the momentum balance holds. ``InfluencePolicy()`` solves everything
    and gives the bits of ``influence=None``.
    """

    stage1: int = 1
    stage2: int = 1
    cycles: int = 0
    warm: bool = True
    initial: str = "solve"
    report: bool = True
    predict: bool = False

    def __post_init__(self) -> None:
        if self.stage1 < 0 or self.stage2 < 0:
            raise ValueError(f"stage1 and stage2 must be >= 0, got {self.stage1}, {self.stage2}")
        if self.cycles < 0:
            raise ValueError(f"cycles must be >= 0, got {self.cycles}")
        if self.initial not in ("solve", "policy"):
            raise ValueError(f"initial must be solve or policy, got {self.initial!r}")

    def stage1_solves(self, k):
        """Whether stage 1 of step ``k`` solves: a Python bool when fixed, else a traced one."""
        if self.stage1 == 1:
            return True
        if self.stage1 == 0:
            return (k == 0) if self.initial == "solve" else False
        return (k % self.stage1) == 0

    def stage2_solves(self, k):
        """Whether stage 2 of step ``k`` solves (as :meth:`stage1_solves`)."""
        if self.stage2 in (0, 1):
            return self.stage2 == 1
        return (k % self.stage2) == 0

    def label(self) -> str:
        text = f"s{self.stage1}-{self.stage2}"
        if self.cycles:
            text += f"+v{self.cycles}" + ("w" if self.warm else "z")
        if self.initial != "solve":
            text += "+" + self.initial
        if self.predict:
            text += "+p"
        return text


def initial_extra(grid: Grid, modes: int, rigid: bool = True, solved: int | None = None,
                  orientation=None, stop: bool = False, flux: bool = False):
    """The extra state entry of a step with ``influence`` or ``sdf_shift`` before the first step.

    ``{"k": step, "inf": influence functions per unit coefficient (modes, *grid)}``,
    and for the rigid path also ``"t"`` (time; the deforming state has its
    own) and the iterations and residuals of both stages' solves (``"cg"``,
    ``"res"``, shape ``(2, 1 + modes)``).

    ``solved`` is for a rigid step with a :class:`Mount` or ``bc``: the number
    of free degrees of freedom, whose influence functions are the ones solved
    (``"inf"``, ``"cg"`` and ``"res"`` have ``solved`` in place of ``modes``).
    The entry then also holds ``"force"``, the generalized force the fluid
    exerted on the body over the last step, over ``rho_f``, for all ``modes``.

    ``orientation`` is for a rigid body with ``oriented``: its orientation at
    the start (2D: the angle), kept in the entry ``"orientation"``.

    ``stop`` (with ``solved``) adds ``"stop"`` and ``"stop_side"`` of a
    :class:`AngleStop`; ``flux`` (with ``solved``, bounded grids) adds
    ``"rhs_sum"``, the sum of the pressure right-hand side over the live cells
    in the two stages of the last step (it vanishes when the prescribed
    boundary velocities carry no net flux into the live region).
    """
    if (stop or flux) and solved is None:
        raise ValueError("stop and flux are entries of the rigid step with mount or bc (solved=...)")
    if orientation is not None and not rigid:
        raise ValueError("orientation is for the rigid step (a deforming state has its own)")
    if solved is not None:
        if not rigid:
            raise ValueError("solved is for the rigid step")
        extra = {"k": jnp.asarray(0, dtype=jnp.int32),
                 "inf": jnp.zeros((solved,) + tuple(grid.shape)), "t": jnp.asarray(0.0),
                 "cg": jnp.zeros((2, 1 + solved), dtype=jnp.int32), "res": jnp.zeros((2, 1 + solved)),
                 "force": jnp.zeros(modes)}
        if orientation is not None:
            extra["orientation"] = jnp.asarray(orientation, dtype=extra["t"].dtype)
        if stop:
            extra["stop"] = jnp.zeros((), dtype=extra["t"].dtype)
            extra["stop_side"] = jnp.asarray(0, dtype=jnp.int32)
        if flux:
            extra["rhs_sum"] = jnp.zeros(2, dtype=extra["t"].dtype)
        return extra
    extra = {"k": jnp.asarray(0, dtype=jnp.int32), "inf": jnp.zeros((modes,) + tuple(grid.shape))}
    if rigid:
        extra.update(t=jnp.asarray(0.0), cg=jnp.zeros((2, 1 + modes), dtype=jnp.int32),
                     res=jnp.zeros((2, 1 + modes)))
        if orientation is not None:
            extra["orientation"] = jnp.asarray(orientation, dtype=extra["t"].dtype)
    return extra


def solvers(poisson=None):
    """``(one, many)``: the single and the batched Poisson solve of the coupled steps.

    ``poisson=None``: :func:`fluidcraft.ref.poisson.solve_weighted` and
    :func:`fluidcraft.ref.poisson.solve_weighted_batched`; a solver with the signature of
    ``solve_weighted`` (:func:`fluidcraft.ref.adjoint.solve_weighted_diff`) and ``jax.vmap`` of it.
    """
    if poisson is None:
        return solve_weighted, solve_weighted_batched
    from .adjoint import batched_solver

    return poisson, batched_solver(poisson)


def _stage_solve(rhs_all, mu0, h, phi0, tol, maxiter, policy: InfluencePolicy, store, coef, solve_now):
    """``(phis, iterations, residuals)`` of a stage's pressure and influence problems under ``policy``.

    ``rhs_all`` stacks the pressure right-hand side and the influence ones
    (already scaled by ``coef``) on the leading axis; ``store`` holds the
    influence functions per unit coefficient. ``solve_now`` is a Python bool,
    or a traced one (both branches are compiled, one runs). Solving is the
    batched CG of the default path, call for call.
    """
    m = rhs_all.shape[0] - 1

    def full(_):
        x0 = jnp.stack([phi0] + [jnp.zeros_like(phi0) for _ in range(m)])
        return solve_weighted_batched(rhs_all, mu0, h, x0=x0, tol=tol, maxiter=maxiter)

    def partial(_):
        pre = make_vcycle_stack(mu0, h)
        p, it, rs = solve_weighted_stack(rhs_all[0][..., None], mu0, h, x0=phi0[..., None], tol=tol,
                                         maxiter=maxiter, precond=pre)
        b = jnp.moveaxis(rhs_all[1:], 0, -1)
        apply = weighted_operator_stack(mu0, h)
        x = coef * jnp.moveaxis(store, 0, -1) if policy.warm else None
        for _ in range(policy.cycles):
            x = pre(b) if x is None else x + pre(b - apply(x))
        if x is None:
            x = jnp.zeros_like(b)
        if policy.report:
            r = b - apply(x)
            rr = ops.fixed_sum((r * r).reshape(-1, m), axis=0)
            bb = ops.fixed_sum((b * b).reshape(-1, m), axis=0)
            rel = jnp.sqrt(rr) / jnp.where(bb > 0.0, jnp.sqrt(bb), 1.0)
        else:
            rel = jnp.zeros((m,), dtype=rs.dtype)
        phis = jnp.concatenate([jnp.moveaxis(p, -1, 0), jnp.moveaxis(x, -1, 0)])
        return phis, jnp.concatenate([it, jnp.zeros((m,), dtype=it.dtype)]), jnp.concatenate([rs, rel])

    if isinstance(solve_now, bool):
        return full(None) if solve_now else partial(None)
    return jax.lax.cond(solve_now, full, partial, None)


def make_coupled_step(grid: Grid, nu: float, dt: float, body: RigidBody, walls: Walls,
                      eps_cells: float = 1.0, mode: str = "schur",
                      tol: float = 1e-10, maxiter: int = 500, immerse=mix,
                      corrector: str = "once", closure=None, diagnostics: bool = False,
                      influence: InfluencePolicy | None = None, sdf_shift=None,
                      gravity: Gravity | None = None, mount: Mount | None = None, bc=None,
                      convection=None, stop: AngleStop | None = None, inflow_factor=None, poisson=None):
    """Heun step for the field and one free rigid body.

    ``step(state, control=None) -> state`` with ``state = (u, phi, xc, q, q_prev)``. ``control`` (default
    ``None``: unchanged) sets this step's inputs (:mod:`fluidcraft.ref.control`): ``force``, a generalized force
    over rho_f added to ``body.force`` in both stages (also for a deforming body), ``inflow``, the factor of
    the inflow sides over the step (rigid body with ``bc``), and for a deforming body ``gait``, the rate of its
    gait state (the state's ``t``, a scalar or a vector the body's midline reads) held over the step: the shape is
    measured at ``t`` and ``t + dt * gait`` and the deformation velocity is the derivative along ``gait``; without
    it the gait state is the time. The state:
    ``xc`` the body centre, ``q`` the generalized velocity, ``q_prev`` the one
    before (used only by the explicit mode). ``mode="schur"`` couples
    implicitly; ``mode="explicit"`` moves the body with ``q_n`` during the step
    and updates ``q`` afterwards from the lagged hydrodynamic force, the classic
    partitioned scheme that diverges when the added mass exceeds the body mass.

    ``immerse`` is the immersion slot; it must be affine in ``(f, b)`` with
    ``immerse(0, b=0) = 0``, so ``immerse(0, b=e)`` is its response to ``e``.
    ``corrector`` follows :func:`fluidcraft.ref.stepper.corrector_input`. With
    ``"once"`` the second branch immerses ``u + dt R(u1)`` with its own body
    velocity ``V2`` (the body's forward-Euler candidate) and the step ends at
    ``q_next = (q1 + V2) / 2``, which is what the field inside the body holds.
    ``closure(u, imm, h)``, if given, is the field the momentum right-hand side
    reads, built with the geometry and body velocity of the state it acts on.

    A :class:`DeformingBody` takes the path of :func:`_make_deforming_step`,
    with two more state entries and optional ``diagnostics``; the rigid path
    below is unchanged.

    Two opt-in options of the K3 preparation, both
    default ``None`` (the path above, operation for operation):

    * ``influence`` (an :class:`InfluencePolicy`): how the stages obtain the
      influence functions of the rigid modes (review R2);
    * ``sdf_shift(t) -> length``: added to the signed distances of the body
      and of the walls when the geometry of time ``t`` is measured (stage 1
      at ``t_n``, stage 2 at ``t_n + dt``); negative grows the body into the
      fluid. A constant is the wall shift of
      :func:`fluidcraft.ref.bdim.wall_offset_cells`; a function of time lets it
      grow from zero after an impulsive start (review R5).

    With either option the rigid state gains a sixth entry,
    :func:`initial_extra` (``rigid=True``): the step count, the time, the
    stored influence functions and the iterations and residuals of the last
    step's solves. The deforming state gains an eighth entry with
    ``influence`` only (``rigid=False``; it has its own time).

    ``gravity`` (a :class:`Gravity`, rigid bodies only; default ``None``, the
    step above operation for operation) adds the weight minus the buoyancy
    of the body to its external force in both stages (and to the lagged force
    of ``mode="explicit"``).

    Two more options of the rigid step, both
    default ``None`` (the step above, operation for operation):

    * ``mount`` (a :class:`Mount`): a linear spring and damper on the
      translations, implicit in the Schur system, and locked degrees of
      freedom (``mode="schur"`` only);
    * ``bc``: the per-direction side conditions of
      :mod:`fluidcraft.ref.boundary` for a bounded ``grid`` (``mode="schur"``
      only, without ``influence``). The momentum right-hand side, the ghost
      fill before every immersion, the outflow correction before every
      projection and the Poisson weights are those of
      :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`; the rigid modes
      are masked to the faces that carry flux. The body must stay clear of
      the domain boundaries. The initial velocity must be filled
      (:func:`fluidcraft.ref.boundary.make_fill`).

    ``walls`` may be ``None`` with either option: the body is then the only
    immersed boundary. With ``bc`` and ``walls`` the fixed walls are immersed
    in the bounded box (a channel with a cavity between an inlet and an
    outlet); the rigid modes are then masked by the owner and by the faces
    that carry flux, and the walls may reach the domain boundaries.

    ``poisson`` (default None: :func:`fluidcraft.ref.poisson.solve_weighted` and its batched form, the step
    above unchanged) is a solver with the signature of ``solve_weighted``;
    :func:`fluidcraft.ref.adjoint.solve_weighted_diff` makes the step differentiable. The stacked solves of
    the pressure and the rigid-mode responses then run as ``jax.vmap`` of that solver (the ``"vmap"`` layout
    of :func:`fluidcraft.ref.poisson.solve_weighted_batched`). Not with ``influence``.

    Two more options of the rigid step, default
    ``None`` (the step above, operation for operation):

    * ``stop`` (a :class:`AngleStop`): limits of the angle of an oriented 2D body
      whose rotation a ``mount`` leaves free;
    * ``inflow_factor`` (with ``bc``): a function ``g(t)`` of the time, a
      scalar or a vector with one entry per profile of the inflow sides
      (:func:`fluidcraft.ref.boundary.make_fill`). As in
      :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` the first
      right-hand side reads the boundary values at ``t`` and everything else
      of the step takes them at ``t + dt``; the time is the state entry's.

    ``convection`` is the convection scheme of the momentum right-hand side,
    for the rigid body as for the deforming one: ``None`` (the default scheme,
    ``ops.DEFAULT_CONVECTION``), a name of ``ops.CONVECTION`` or an operator,
    resolved on ``grid`` by :func:`fluidcraft.ref.boundary.convection_for`
    (``"central"`` is :func:`fluidcraft.ref.ops.convection_central` itself; an
    operator must not read beyond the first ghost layer of a bounded grid).

    A body with ``oriented`` (:class:`RigidBody`) also has the sixth state
    entry, with ``"orientation"`` (``initial_extra(..., orientation=...)``):
    every geometry of the step is measured at the orientation of its time.

    With ``mount`` or ``bc`` the rigid state has the sixth entry
    ``initial_extra(grid, modes, solved=number of free degrees of freedom)``:
    step count, time, the iterations and residuals of the last step's solves
    (the pressure and the free modes) and ``"force"``, the generalized force
    of the fluid on the body over the last step, over ``rho_f``: ``-Q / dt +
    M (q_(n+1) - q_n) / dt`` with ``Q`` the step's impulse and ``M`` the mass
    matrix of the second stage. It belongs to the middle of the step, and for
    the free degrees of freedom it satisfies ``s M (q_(n+1) - q_n) / dt =
    force + external force`` to round-off.
    """
    if isinstance(body, DeformingBody):
        if gravity is not None:
            raise ValueError("gravity is an option of the rigid-body step")
        if mount is not None or bc is not None:
            raise ValueError("mount and bc are options of the rigid-body step")
        if poisson is not None and influence is not None:
            raise ValueError("poisson is an option of the path without influence")
        return _make_deforming_step(grid, nu, dt, body, walls, eps_cells, mode, tol, maxiter,
                                    immerse, corrector, closure, diagnostics, influence=influence,
                                    sdf_shift=sdf_shift, convection=convection, poisson=poisson)
    if mode not in ("schur", "explicit"):
        raise ValueError(mode)
    if corrector not in CORRECTORS:
        raise ValueError(f"unknown corrector {corrector!r}")
    if influence is not None and mode != "schur":
        raise ValueError("influence policies need mode='schur'")
    if poisson is not None and influence is not None:
        raise ValueError("poisson is an option of the path without influence")
    bounded = bc is not None
    reporting = mount is not None or bounded
    if reporting and mode != "schur":
        raise ValueError("mount and bc need mode='schur'")
    if bounded and influence is not None:
        raise ValueError("influence policies are not available on a bounded grid")
    if inflow_factor is not None and not bounded:
        raise ValueError("inflow_factor needs bc")
    if walls is None and not reporting:
        raise ValueError("a rigid body without walls needs mount or bc")
    oriented = bool(getattr(body, "oriented", False))
    if oriented and mode != "schur":
        raise ValueError("an oriented body couples with mode='schur' only")
    if stop is not None:
        if not oriented or mount is None or grid.ndim != 2:
            raise ValueError("a stop needs an oriented 2D body with a mount")
        if mount.free is None or not mount.free[-1]:
            raise ValueError("a stop needs the rotation to be free")
        lim_lo = -math.inf if stop.lower is None else float(stop.lower)
        lim_hi = math.inf if stop.upper is None else float(stop.upper)
        if not lim_lo < lim_hi:
            raise ValueError("a stop needs lower < upper")
    extended = influence is not None or sdf_shift is not None or reporting or oriented
    h, n = grid.h, grid.ndim
    solve_one, solve_many = solvers(poisson)
    vol = h ** n
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    centres = tuple(jnp.asarray(p) for p in grid.centres())
    if walls is not None:
        wall_d, wall_n, wall_b = [], [], []
        for d in range(n):
            dist, normal = walls.sdf(faces[d])
            wall_d.append(jnp.asarray(dist))
            wall_n.append(tuple(jnp.asarray(c) for c in normal))
            wall_b.append(jnp.asarray(walls.velocity(faces[d])[d]))
        wall_dc = jnp.asarray(walls.sdf(centres)[0])
    s = float(body.density_ratio)
    force = jnp.asarray(body.force)
    rhs = make_rhs(h, nu, convection_for(grid, convection))
    sigma = jnp.zeros(grid.shape)
    n_modes = int(force.shape[0])
    if bounded:
        fill, correct, rhs_bounded = _momentum_parts(grid, nu, bc, convection, closure)
        # the rigid modes on the faces that carry flux, the pressure impulse on the interior cells
        face_w = tuple(jnp.asarray(w, dtype=sigma.dtype) for w in grid.face_weights())
        cell_w = jnp.asarray(grid.cell_mask(), dtype=sigma.dtype)
    else:
        face_w, cell_w = None, jnp.ones(grid.shape, dtype=sigma.dtype)
    if mount is None:
        sel = tuple(range(n_modes))
    else:
        if len(mount.stiffness) != n or len(mount.damping) != n or len(mount.anchor) != n:
            raise ValueError(f"a mount needs {n} stiffnesses, dampings and anchor coordinates")
        free = (True,) * n_modes if mount.free is None else tuple(bool(v) for v in mount.free)
        if len(free) != n_modes:
            raise ValueError(f"mount.free needs {n_modes} entries, got {len(free)}")
        sel = tuple(k for k in range(n_modes) if free[k])
        pad = [0.0] * (n_modes - n)
        spring = jnp.asarray([float(v) for v in mount.stiffness] + pad, dtype=force.dtype)
        # d(-F_mount) / d(q_end): the spring over x_mid and the damper over V_mid
        implicit = jnp.asarray([0.25 * dt * float(k) + 0.5 * float(c)
                                for k, c in zip(mount.stiffness, mount.damping)] + pad,
                               dtype=force.dtype)
        anchor = tuple(float(v) for v in mount.anchor)
        rows = jnp.asarray(sel, dtype=jnp.int32)
        # (n_modes, free): puts the solved velocity changes back on the generalized velocity
        pick = jnp.asarray([[1.0 if k == j else 0.0 for j in sel] for k in range(n_modes)],
                           dtype=force.dtype).reshape(n_modes, len(sel))
    if gravity is None:
        def external(mass):
            return force
    else:
        if len(gravity.acceleration) != n:
            raise ValueError(f"gravity needs {n} components, got {len(gravity.acceleration)}")
        g_vec = jnp.asarray(gravity.acceleration, dtype=force.dtype)
        if gravity.volume is None:
            def external(mass):
                # (s - 1) M[:, :n] g, written out (fixed order, no library GEMV)
                return force + (s - 1.0) * _matvec(mass[:, :n], g_vec)
        else:
            weight = (s - 1.0) * float(gravity.volume) * jnp.concatenate(
                [g_vec, jnp.zeros(force.shape[0] - n, dtype=force.dtype)])
            def external(mass):
                return force + weight

    weak_link = float(getattr(body, "weak_link", 0.0))
    link_sweeps = 4 * int(math.ceil(eps_cells)) + 2

    def body_sdf(points, xc, ang):
        return body.sdf(points, xc, ang) if oriented else body.sdf(points, xc)

    def pinned(imm, dist_c):
        """The weak-link pinning of the deforming path: pinned faces get mu0 = mu1 = 0."""
        mu0 = _pin_weak_cells(imm.mu0, kern0(dist_c / (eps_cells * h)), weak_link, link_sweeps)
        mu1n = tuple(tuple(jnp.where(m == 0.0, 0.0, c) for c in row) for m, row in zip(mu0, imm.mu1n))
        return dataclasses.replace(imm, mu0=mu0, mu1n=mu1n)

    def _geometry_alone(xc, q, shift=None, ang=None):
        # the body is the only immersed boundary: it owns every face (that carries flux)
        dist, normal = [], []
        for d in range(n):
            db, nb = body_sdf(faces[d], xc, ang)
            dist.append(db if shift is None else db + shift)
            normal.append(tuple(nb))
        rigid = rigid_modes(faces, xc)
        if face_w is None:
            modes = [tuple(m) for m in rigid]
        else:
            modes = [tuple(o * c for o, c in zip(face_w, m)) for m in rigid]
        bvel = tuple(sum(q[k] * modes[k][d] for k in range(len(modes))) for d in range(n))
        imm = immersion(dist, normal, bvel, eps_cells * h, sigma)
        if weak_link > 0.0:
            dc = body_sdf(centres, xc, ang)[0]
            imm = pinned(imm, dc if shift is None else dc + shift)
        return imm, modes, rigid, cell_w

    def geometry(xc, q, t=None, ang=None):
        if walls is None:
            return _geometry_alone(xc, q, None if sdf_shift is None else sdf_shift(t), ang)
        if sdf_shift is not None:
            return _geometry_shifted(xc, q, sdf_shift(t), ang)
        dist, normal, own = [], [], []
        for d in range(n):
            db, nb = body_sdf(faces[d], xc, ang)
            o = db < wall_d[d]
            dist.append(jnp.where(o, db, wall_d[d]))
            normal.append(tuple(jnp.where(o, a, b) for a, b in zip(nb, wall_n[d])))
            own.append(o.astype(sigma.dtype))
        own_c = (body_sdf(centres, xc, ang)[0] < wall_dc).astype(sigma.dtype)
        rigid = rigid_modes(faces, xc)
        modes = [tuple(o * c for o, c in zip(own, m)) for m in rigid]
        if face_w is not None:           # bounded grid: the faces that carry flux, the interior cells
            modes = [tuple(w * c for w, c in zip(face_w, m)) for m in modes]
            own_c = own_c * cell_w
        bvel = tuple(own[d] * sum(q[k] * modes[k][d] for k in range(len(modes)))
                     + (1.0 - own[d]) * wall_b[d] for d in range(n))
        imm = immersion(dist, normal, bvel, eps_cells * h, sigma)
        if weak_link > 0.0:
            imm = pinned(imm, jnp.minimum(body_sdf(centres, xc, ang)[0], wall_dc))
        return imm, modes, rigid, own_c

    def _geometry_shifted(xc, q, shift, ang=None):
        # the same arithmetic as shifting both signed distance functions (fluidcraft.cases.bodies.cylinder_added_mass_2d._shifted)
        dist, normal, own = [], [], []
        for d in range(n):
            db, nb = body_sdf(faces[d], xc, ang)
            db, wd = db + shift, wall_d[d] + shift
            o = db < wd
            dist.append(jnp.where(o, db, wd))
            normal.append(tuple(jnp.where(o, a, b) for a, b in zip(nb, wall_n[d])))
            own.append(o.astype(sigma.dtype))
        own_c = ((body_sdf(centres, xc, ang)[0] + shift) < (wall_dc + shift)).astype(sigma.dtype)
        rigid = rigid_modes(faces, xc)
        modes = [tuple(o * c for o, c in zip(own, m)) for m in rigid]
        if face_w is not None:
            modes = [tuple(w * c for w, c in zip(face_w, m)) for m in modes]
            own_c = own_c * cell_w
        bvel = tuple(own[d] * sum(q[k] * modes[k][d] for k in range(len(modes)))
                     + (1.0 - own[d]) * wall_b[d] for d in range(n))
        imm = immersion(dist, normal, bvel, eps_cells * h, sigma)
        if weak_link > 0.0:
            imm = pinned(imm, jnp.minimum(body_sdf(centres, xc, ang)[0] + shift, wall_dc + shift))
        return imm, modes, rigid, own_c

    def project(w, imm, phi0):
        phi, _, _ = solve_one(ops.divergence(w, h), imm.mu0, h, x0=phi0, tol=tol,
                                   maxiter=maxiter)
        g = ops.gradient(phi, h)
        return tuple(a - m * b for a, m, b in zip(w, imm.mu0, g)), phi

    def impulse(imm, modes, rigid, own_c, mixed, f, phi):
        """Generalized impulse the body gives the field: mixing part plus pressure part."""
        mix_part = jnp.stack([_dot(e, tuple(a - b for a, b in zip(mixed, f)), vol) for e in modes])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(own_c * phi * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h))
            for e in rigid])
        return mix_part + pres_part

    def stage(f_in, f_ref, base, coef, q_base, xc, v_star, q_n, q_half, phi0, t=None, store=None,
              solve_now=True, x_n=None, ang=None, factor=None, bound=None, push=None):
        """Couple one stage; ``q_half`` is the impulse already accumulated this step.

        The stage field is ``base + coef * immerse(f_in)`` with body velocity
        ``v``; ``f_ref`` is the unmixed field it replaces (the impulse is the
        difference) and the body ends the stage at ``q_base + coef * v``.
        Returns ``(u, phi, v, impulse, extra, mass)``; ``extra`` is ``None``,
        or with ``influence`` the influence functions per unit ``coef`` and
        the iterations and residuals of the stage's solves (with ``mount`` or
        ``bc`` and no ``influence``: ``None`` and the iterations and
        residuals). ``x_n`` is the centre at the start of the step, which a
        :class:`Mount` reads; ``ang`` the orientation of an oriented body
        at the stage's time; ``factor`` the inflow factor of the stage's
        boundary values. ``bound = (q_lo, q_hi, q_at_lo, q_at_hi)`` is the
        :class:`AngleStop` of this stage on the rotation the stage ends with: a
        free solution below ``q_lo`` (above ``q_hi``) is replaced by the
        solution with that velocity set to ``q_at_lo`` (``q_at_hi``). The
        seventh value returned holds what the options report: ``"rhs_sum"``
        on a bounded grid, ``"stop"`` and ``"side"`` with ``bound``.
        """
        aux = {}
        imm, modes, rigid, own_c = geometry(xc, v_star, t, ang)
        if bounded:
            g = immerse(fill(f_in, factor), imm, h)
        else:
            g = immerse(f_in, imm, h)
        mixed = g if base is None else tuple(a + coef * b for a, b in zip(base, g))
        if mode == "explicit":
            u, phi = project(mixed, imm, phi0)
            return u, phi, v_star, impulse(imm, modes, rigid, own_c, mixed, f_ref, phi), None, None, aux
        if bounded:
            mixed = correct(mixed)       # the outflow faces: zero net boundary flux
            mu = tuple(m * w for m, w in zip(imm.mu0, face_w))
        else:
            mu = imm.mu0
        # the pressure solve and the influence solves share the operator: one batched CG
        zero = tuple(jnp.zeros_like(c) for c in f_in)
        if mount is None:
            ws = [tuple(coef * c for c in immerse(zero, with_body(imm, e), h)) for e in modes]
        else:
            ws = [tuple(coef * c for c in immerse(zero, with_body(imm, modes[k]), h)) for k in sel]
        if bounded:
            live = jnp.logical_not(dead_cells(mu))
            rhs = jnp.stack([jnp.where(live, ops.divergence(mixed, h), 0.0)]
                            + [jnp.where(live, ops.divergence(w, h), 0.0) for w in ws])
            aux["rhs_sum"] = ops.fixed_sum(rhs[0])
        else:
            rhs = jnp.stack([ops.divergence(mixed, h)] + [ops.divergence(w, h) for w in ws])
        if influence is None:
            x0 = jnp.stack([phi0] + [jnp.zeros_like(phi0) for _ in ws])
            if reporting:
                phis, iters, res = solve_many(
                    rhs, mu, h, x0=x0, tol=tol, maxiter=maxiter,
                    periodic=grid.periodic if bounded else None)
                extra = (None, iters, res)
            else:
                phis, _, _ = solve_many(rhs, imm.mu0, h, x0=x0, tol=tol, maxiter=maxiter)
                extra = None
        else:
            phis, iters, res = _stage_solve(rhs, imm.mu0, h, phi0, tol, maxiter, influence, store,
                                            coef, solve_now)
            extra = (phis[1:] / coef, iters, res)
        phi = phis[0]
        u = tuple(a - m * b for a, m, b in zip(mixed, mu, ops.gradient(phi, h)))
        imp = impulse(imm, modes, rigid, own_c, mixed, f_ref, phi)
        responses = [(w, phis[1 + k]) for k, w in enumerate(ws)]
        n_modes = len(modes)
        mass = jnp.stack([jnp.stack([_dot(modes[j], tuple((1.0 - m) * c for m, c in
                                                          zip(imm.mu0, modes[k])), vol)
                                     for k in range(n_modes)]) for j in range(n_modes)])
        if not responses:                # every degree of freedom is locked: nothing to solve
            return u, phi, v_star, imp, extra, mass, aux
        d_imp = jnp.stack([
            impulse(imm, modes, rigid, own_c,
                    tuple(a + b for a, b in zip(f_ref, w)), f_ref, phi_k)
            for w, phi_k in responses], axis=1)  # d_imp[j, k] = dQ_j / dv_k
        q_end = q_base + coef * v_star
        applied = external(mass) if push is None else external(mass) + push
        residual = (s - 1.0) * mass @ (q_end - q_n) / dt + (q_half + imp) / dt - applied
        if mount is None:
            jac = coef * (s - 1.0) * mass / dt + d_imp / dt
            dv = jnp.linalg.solve(jac, -residual)
        else:
            # the mounting force at the middle of the step, implicit in q_end (class Mount);
            # the system is the free rows and columns
            offset = jnp.stack([x_n[k] - anchor[k] for k in range(n)]
                               + [jnp.zeros_like(x_n[0])] * (n_modes - n))
            residual = residual + spring * offset + implicit * (q_n + q_end)
            body_part = coef * ((s - 1.0) * mass / dt + jnp.diag(implicit))
            jac = body_part[rows][:, rows] + d_imp[rows] / dt
            dv = jnp.linalg.solve(jac, -residual[rows])
            if bound is not None:
                # the stop: the free solution first; past a limit, the rotation's row is replaced by
                # the prescribed velocity and the other free rows are solved with it
                c, jc = n_modes - 1, len(sel) - 1          # the rotation: last mode, last free row
                q_lo, q_hi, q_at_lo, q_at_hi = bound
                q_free = q_base[c] + coef * (v_star[c] + dv[jc])
                low, high = q_free < q_lo, q_free > q_hi
                hit = jnp.logical_or(low, high)
                dv_set = (jnp.where(low, q_at_lo, q_at_hi) - q_base[c]) / coef - v_star[c]
                dv_set = jnp.where(hit, dv_set, 0.0)       # finite also where no limit is set
                unit = jnp.zeros((len(sel),), dtype=jac.dtype).at[jc].set(1.0)
                jac_c = jac.at[jc].set(unit)
                rhs_c = (-residual[rows]).at[jc].set(dv_set)
                dv_c = jnp.linalg.solve(jac_c, rhs_c).at[jc].set(dv_set)
                dv = jnp.where(hit, dv_c, dv)
                reaction = residual[rows][jc] + sum(jac[jc, k] * dv[k] for k in range(len(sel)))
                aux["stop"] = jnp.where(hit, reaction, 0.0)
                aux["side"] = high.astype(jnp.int32) - low.astype(jnp.int32)
        u = tuple(ud + sum(dv[k] * (w[d] - mu[d] * ops.gradient(pk, h)[d])
                           for k, (w, pk) in enumerate(responses))
                  for d, ud in enumerate(u))
        phi = phi + sum(dv[k] * pk for k, (_, pk) in enumerate(responses))
        if mount is None:
            return u, phi, v_star + dv, imp + d_imp @ dv, extra, mass, aux
        return u, phi, v_star + pick @ dv, imp + d_imp @ dv, extra, mass, aux

    def momentum(u, xc, q, t=None, ang=None, factor=None):
        if bounded:
            return rhs_bounded(u, None if closure is None else geometry(xc, q, t, ang)[0], factor)
        if closure is None:
            return rhs(u)
        return rhs(closure(u, geometry(xc, q, t, ang)[0], h))

    def step(state, control=None):
        ctl = take(control, ("force", "inflow"), "coupled step")
        push = None if "force" not in ctl else vector(ctl["force"], n_modes, "force", "coupled step")
        if "inflow" in ctl and not bounded:
            raise ValueError("coupled step: an inflow control needs a bounded grid (bc)")
        if extended:
            u, phi, xc, q, q_prev, ext = state
            count, t, store = ext["k"], ext["t"], ext["inf"]
            solve1 = True if influence is None else influence.stage1_solves(count)
            t1 = t + dt
        else:
            u, phi, xc, q, q_prev = state
            t = t1 = store = None
            solve1 = True
        # the orientation at t_n and its forward-Euler prediction at t_n + dt, as the centre below
        ang = ext["orientation"] if oriented else None
        ang1 = body.advance(ang, q[n:], dt) if oriented else None
        now = new = bound1 = bound2 = None
        if "inflow" in ctl:
            now, new = control_inflow(ctl["inflow"], "coupled step")
        elif inflow_factor is not None:
            now, new = inflow_factor(t), inflow_factor(t1)
        if stop is not None:
            ang1 = jnp.clip(ang1, lim_lo, lim_hi)
            reach_lo, reach_hi = (lim_lo - ang) / dt, (lim_hi - ang) / dt
            bound1 = (reach_lo, reach_hi, reach_lo, reach_hi)
            bound2 = (2.0 * reach_lo - q[-1], 2.0 * reach_hi - q[-1], 0.0, 0.0)
        zq = jnp.zeros_like(q)
        f1 = tuple(a + dt * b for a, b in zip(u, momentum(u, xc, q, t, ang, now)))
        v1_star = 2.0 * q - q_prev if influence is not None and influence.predict else q
        u1, phi1, q1, imp1, x1, _, aux1 = stage(f1, f1, None, 1.0, zq, xc, v1_star, q, zq, phi, t, store,
                                                solve1, xc, ang, new, bound1, push)
        xc1 = tuple(c + dt * q[k] for k, c in enumerate(xc))
        r1 = momentum(u1, xc1, q1, t1, ang1, new)
        w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
        if corrector == "remix":
            f_in, base, coef, q_base = w, None, 1.0, zq
            v2_star = q if mode == "explicit" else q1
        else:
            f_in = tuple(a + dt * c for a, c in zip(u, r1))
            base, coef, q_base = tuple(0.5 * a for a in u1), 0.5, 0.5 * q1
            v2_star = q if mode == "explicit" else 2.0 * q1 - q  # V2 = 2 q_next - q1, q_next ~ q1
        store2 = None if x1 is None else x1[0]
        solve2 = True if influence is None else influence.stage2_solves(count)
        u2, phi2, v2, imp2, x2, mass2, aux2 = stage(f_in, w, base, coef, q_base, xc1, v2_star, q,
                                                    0.5 * imp1, 0.5 * phi1, t1, store2, solve2, xc, ang1,
                                                    new, bound2, push)
        q2 = q_base + coef * v2
        if stop is not None:
            landed = aux2["side"] != 0
            q2 = q2.at[-1].set(jnp.where(landed, 0.0, q2[-1]))
        if mode == "explicit":
            imm, modes, _, _ = geometry(xc, q, t)
            mass = jnp.stack([jnp.stack([_dot(a, tuple((1.0 - m) * c for m, c in
                                                       zip(imm.mu0, b)), vol)
                                         for b in modes]) for a in modes])
            total = 0.5 * imp1 + imp2
            hydro = -total / dt + mass @ (q - q_prev) / dt   # fluid force on the body / rho_f
            applied = external(mass) if push is None else external(mass) + push
            q2 = q + dt * jnp.linalg.solve(s * mass, hydro + applied)
        xc_next = tuple(c + 0.5 * dt * (q[k] + q2[k]) for k, c in enumerate(xc))
        if not extended:
            return (u2, 2.0 * phi2, xc_next, q2, q)
        ext = dict(ext, k=count + 1, t=t1)
        if oriented:
            ext.update(orientation=body.advance(ang, 0.5 * (q[n:] + q2[n:]), dt))
        if stop is not None:
            on_limit = jnp.where(aux2["side"] < 0, lim_lo, lim_hi)
            ext.update(orientation=jnp.where(landed, on_limit, jnp.clip(ext["orientation"], lim_lo, lim_hi)))
            if "stop" in ext:
                ext.update(stop=aux2["stop"], stop_side=aux2["side"])
        if extended and "rhs_sum" in ext:
            ext.update(rhs_sum=jnp.stack([aux1["rhs_sum"], aux2["rhs_sum"]]))
        if influence is not None:
            ext.update(inf=x2[0], cg=jnp.stack([x1[1], x2[1]]), res=jnp.stack([x1[2], x2[2]]))
        elif reporting:
            ext.update(cg=jnp.stack([x1[1], x2[1]]), res=jnp.stack([x1[2], x2[2]]))
        if reporting:
            # the fluid's force on the body over the step, over rho_f (middle of the step)
            ext.update(force=-(0.5 * imp1 + imp2) / dt + mass2 @ (q2 - q) / dt)
        if bounded:
            u2 = fill(u2, new)
        return (u2, 2.0 * phi2, xc_next, q2, q, ext)

    step.controls = {"force": (n_modes,), **({"inflow": ()} if bounded else {})}
    return step


# --------------------------------------------------------------------------- deforming bodies

class _Shape(NamedTuple):
    """Geometry of a deforming body at one pose, and its momentum-free deformation velocity."""

    dist: tuple
    normal: tuple
    mu0: tuple
    fluid_c: jax.Array        # mu0 at the cell centres, the weight of the compatibility source
    own: tuple
    own_c: jax.Array
    rigid: list
    modes: list
    udef: tuple
    sigma: jax.Array
    correction: jax.Array
    mass: jax.Array
    extent: jax.Array


def _matvec(a, x):
    """``a x`` for a small matrix, written out (no library GEMV on the dynamics path)."""
    return sum(a[:, k] * x[k] for k in range(x.shape[0]))


_WEAK = 1e-6   # live cells whose faces all weigh less than this are reported as weak


def _pin_weak_cells(mu0, fluid_c, threshold, sweeps):
    """Zero the faces of the live cells not linked to the fluid through faces with ``mu0 >= threshold``.

    The link grows from the live cells with ``fluid_c >= 1/2`` (centre on the
    fluid side) for ``sweeps`` cells; the face ``d`` at stored index ``i``
    joins cells ``i - e_d`` and ``i``. Only boolean gathers.
    """
    n = len(mu0)
    live = jnp.logical_not(dead_cells(mu0))
    strong = tuple(m >= threshold for m in mu0)

    def sweep(_, reached):
        out = reached
        for d in range(n):
            out = (out | (strong[d] & jnp.roll(reached, 1, axis=d))
                   | (jnp.roll(strong[d], -1, axis=d) & jnp.roll(reached, -1, axis=d)))
        return out & live

    reached = jax.lax.fori_loop(0, sweeps, sweep, live & (fluid_c >= 0.5))
    weak = live & jnp.logical_not(reached)
    return tuple(jnp.where(weak | jnp.roll(weak, 1, axis=d), 0.0, mu0[d]) for d in range(n))


def _make_deforming_step(grid: Grid, nu: float, dt: float, body: DeformingBody, walls, eps_cells,
                         mode, tol, maxiter, immerse, corrector, closure, diagnostics,
                         influence: InfluencePolicy | None = None, sdf_shift=None, convection=None, poisson=None):
    """Heun step for the field and one self-propelled deforming body.

    ``state = (u, phi, xc, q, q_prev, orientation, t)``. The body velocity on
    the faces it owns is ``b = sum_k q_k e_k + u_def``, with the rigid modes
    ``e_k`` about ``xc`` (nearest periodic image) and the deformation velocity
    made free of momentum on the grid (:func:`fluidcraft.ref.free_body.momentum_free`,
    weights ``1 - mu0``): ``u_def -> u_def - c . e``. The frame of the body
    (``xc`` and the orientation) therefore moves with ``q - c``, which is the
    motion of the outline that ``measure`` draws, while ``q`` is the velocity
    whose generalized momentum the body carries.

    The projection solves ``D(mu0 G phi) = D u* - sigma`` on the live cells
    with ``sigma = (1 - mu0) D u_def`` (if ``body.sigma``). ``sigma`` does not
    depend on ``q``, so the influence functions of the rigid modes are those
    of a rigid body and the Schur complement on ``q`` is as in the rigid path.
    On a periodic domain the problem is singular, and a deforming body makes
    its right-hand side incompatible: the dead core changes area, and sigma
    sums to the band's share of that only up to discretization (the eel of
    B5 also changes its total area). The imbalance is therefore spread over
    the live cells in proportion to ``mu0`` at their centres, a source in the
    fluid that stands in for the far field of free space; without it the CG
    stalls at ``maxiter``.
    The mass matrix changes as the body deforms, so the balance is written for
    the momentum of the body region: ``(s - 1) (M q_end - M_n q_n) / dt +
    Q / dt = F``, ``M_n`` at the start of the step. With ``s = 1`` it states
    that the field's total generalized momentum is conserved.

    With ``diagnostics`` the step returns ``(state, info)``: CG iterations and
    relative residuals of the eight solves, the source removed for
    compatibility in each stage (its integral, L^2/T), the corrections ``c``
    of both stages, the frame velocity over the step, the body extent and the
    total field momentum after the step.

    ``influence`` and ``sdf_shift`` are the opt-in options of
    :func:`make_coupled_step` (default ``None``: this path unchanged). The
    shift moves the measured distances on the faces and at the centres
    (and the walls'), so the weights, the divergence source and the
    compatibility weights all see the shifted body; ``influence`` adds the
    state entry :func:`initial_extra` (``rigid=False``), and its diagnostics
    report zero iterations and the residual of reused functions.
    ``convection`` is the scheme of the momentum right-hand side (``None``: the
    default scheme; a name or an operator, :func:`fluidcraft.ref.boundary.convection_for`).
    """
    if mode != "schur":
        raise ValueError("a deforming body couples with mode='schur' only")
    if corrector not in CORRECTORS:
        raise ValueError(f"unknown corrector {corrector!r}")
    if grid.ndim == 2:
        if len(body.force) != 3:
            raise ValueError(f"2D deforming body needs 3 force components, got {len(body.force)}")
    elif grid.ndim == 3:
        if len(body.force) not in (4, 6):
            raise ValueError(
                f"3D deforming body needs 4 (Vx, Vy, Vz, Omega_z) or 6 force components, got {len(body.force)}"
            )
    else:
        raise NotImplementedError(f"deforming bodies require 2D or 3D grids, got {grid.ndim}D")
    h, n = grid.h, grid.ndim
    solve_one, solve_many = solvers(poisson)
    vol = h ** n
    eps = eps_cells * h
    link_sweeps = 4 * int(math.ceil(eps_cells)) + 2      # from the fluid side across the band
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    dtype = faces[0][0].dtype
    period = tuple(length if p else None for length, p in zip(grid.lengths, grid.periodic))
    if walls is not None:
        centres = tuple(jnp.asarray(p) for p in grid.centres())
        wall_d, wall_n, wall_b = [], [], []
        for d in range(n):
            dist, normal = walls.sdf(faces[d])
            wall_d.append(jnp.asarray(dist))
            wall_n.append(tuple(jnp.asarray(c) for c in normal))
            wall_b.append(jnp.asarray(walls.velocity(faces[d])[d]))
        wall_dc = jnp.asarray(walls.sdf(centres)[0])
    s = float(body.density_ratio)
    force = jnp.asarray(body.force)
    rhs = make_rhs(h, nu, convection_for(grid, convection))

    def shape(xc, orientation, t, rate=None):
        smp = body.measure(xc, orientation, t) if rate is None else body.measure(xc, orientation, t, rate)
        walls_d, walls_dc = (wall_d, wall_dc) if walls is not None else (None, None)
        if sdf_shift is not None:
            shift = sdf_shift(t)
            smp = smp._replace(dist=tuple(dd + shift for dd in smp.dist), dist_c=smp.dist_c + shift)
            if walls is not None:
                walls_d, walls_dc = [wd + shift for wd in wall_d], wall_dc + shift
        if walls is None:
            dist, normal = tuple(smp.dist), tuple(smp.normal)
            own = tuple(jnp.ones(grid.shape, dtype) for _ in range(n))
            own_c = jnp.ones(grid.shape, dtype)
        else:
            dist, normal, own = [], [], []
            for d in range(n):
                o = smp.dist[d] < walls_d[d]
                dist.append(jnp.where(o, smp.dist[d], walls_d[d]))
                normal.append(tuple(jnp.where(o, a, b) for a, b in zip(smp.normal[d], wall_n[d])))
                own.append(o.astype(dtype))
            dist, normal, own = tuple(dist), tuple(normal), tuple(own)
            own_c = (smp.dist_c < walls_dc).astype(dtype)
        dist_c = smp.dist_c if walls is None else jnp.minimum(smp.dist_c, walls_dc)
        fluid_c = kern0(dist_c / eps)
        rigid = rigid_modes(faces, xc, period)
        if n == 3 and len(body.force) == 4:
            rigid = [*rigid[:3], rigid[5]]
        modes = [tuple(o * c for o, c in zip(own, m)) for m in rigid]
        mu0 = tuple(kern0(dd / eps) for dd in dist)                  # as in ``immersion``
        if body.weak_link > 0.0:
            mu0 = _pin_weak_cells(mu0, fluid_c, body.weak_link, link_sweeps)
        weight = tuple(1.0 - m for m in mu0)
        udef = tuple(o * v for o, v in zip(own, smp.velocity))
        free, c, mass = momentum_free(udef, modes, weight, vol)
        if body.sigma:
            sigma = own_c * divergence_source(udef, smp.dist_c, eps, h)
        else:
            sigma = jnp.zeros(grid.shape, dtype)
        return _Shape(dist, normal, mu0, fluid_c, own, own_c, rigid, modes, free,
                      sigma, c, mass, smp.extent)

    def immersed(shp, q):
        bvel = []
        for d in range(n):
            b = sum(q[k] * shp.modes[k][d] for k in range(len(shp.modes))) + shp.udef[d]
            if walls is not None:
                b = shp.own[d] * b + (1.0 - shp.own[d]) * wall_b[d]
            bvel.append(b)
        imm = immersion(shp.dist, shp.normal, tuple(bvel), eps, shp.sigma)
        if body.weak_link > 0.0:
            # pinned faces act as deep body faces, mu0 = mu1 = 0, so that a rigid mode stays
            # divergence-free on the dead cells and the influence problems stay compatible
            mu1n = tuple(tuple(jnp.where(m == 0.0, 0.0, c) for c in row)
                         for m, row in zip(shp.mu0, imm.mu1n))
            imm = dataclasses.replace(imm, mu0=shp.mu0, mu1n=mu1n)
        return imm

    def impulse(imm, shp, mixed, f, phi):
        """Generalized impulse the body gives the field: mixing part plus pressure part."""
        mix_part = jnp.stack([_dot(e, tuple(a - b for a, b in zip(mixed, f)), vol) for e in shp.modes])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(shp.own_c * phi
                                * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h))
            for e in shp.rigid])
        return mix_part + pres_part

    def stage(f_in, f_ref, base, coef, q_base, shp, v_star, q_n, mass_n, q_half, phi0, store=None,
              solve_now=True, push=None):
        """As the rigid stage; ``mass_n`` is the mass matrix at the start of the step.

        Returns ``(u, phi, v, impulse, stats, influence per unit coef or None)``.
        """
        imm = immersed(shp, v_star)
        g = immerse(f_in, imm, h)
        mixed = g if base is None else tuple(a + coef * b for a, b in zip(base, g))
        zero = tuple(jnp.zeros_like(c) for c in f_in)
        ws = [tuple(coef * c for c in immerse(zero, with_body(imm, e), h)) for e in shp.modes]
        live = jnp.logical_not(dead_cells(imm.mu0))
        rhs0 = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
        # A deforming body changes the area of its dead core (and sigma sums to the band's share
        # of d(area)/dt only up to discretization), so on a periodic domain the singular problem
        # needs a compatible right-hand side: the imbalance becomes a source spread over the
        # fluid in proportion to mu0 at the centres, as a free-space far field would absorb it.
        fluid = jnp.where(live, shp.fluid_c, 0.0)
        imbalance = ops.fixed_sum(rhs0)
        rhs0 = jnp.where(live, rhs0 - (imbalance / ops.fixed_sum(fluid)) * fluid, 0.0)
        rhs_all = jnp.stack([rhs0] + [jnp.where(live, ops.divergence(w, h), 0.0) for w in ws])
        if influence is None:
            x0 = jnp.stack([phi0] + [jnp.zeros_like(phi0) for _ in ws])
            phis, iters, res = solve_many(rhs_all, imm.mu0, h, x0=x0, tol=tol,
                                                      maxiter=maxiter)
            per_unit = None
        else:
            phis, iters, res = _stage_solve(rhs_all, imm.mu0, h, phi0, tol, maxiter, influence,
                                            store, coef, solve_now)
            per_unit = phis[1:] / coef
        phi = phis[0]
        u = tuple(a - m * b for a, m, b in zip(mixed, imm.mu0, ops.gradient(phi, h)))
        imp = impulse(imm, shp, mixed, f_ref, phi)
        responses = [(w, phis[1 + k]) for k, w in enumerate(ws)]
        d_imp = jnp.stack([
            impulse(imm, shp, tuple(a + b for a, b in zip(f_ref, w)), f_ref, phi_k)
            for w, phi_k in responses], axis=1)  # d_imp[j, k] = dQ_j / dv_k
        q_end = q_base + coef * v_star
        residual = ((s - 1.0) * (_matvec(shp.mass, q_end) - _matvec(mass_n, q_n)) / dt
                    + (q_half + imp) / dt - (force if push is None else force + push))
        jac = coef * (s - 1.0) * shp.mass / dt + d_imp / dt
        dv = jnp.linalg.solve(jac, -residual)
        grads = [ops.gradient(pk, h) for _, pk in responses]
        u = tuple(ud + sum(dv[k] * (w[d] - imm.mu0[d] * gk[d])
                           for k, ((w, _), gk) in enumerate(zip(responses, grads)))
                  for d, ud in enumerate(u))
        phi = phi + sum(dv[k] * pk for k, (_, pk) in enumerate(responses))
        # the weakest live cell (largest weight of its faces) and the right-hand side on weak cells
        strength = None
        for d in range(n):
            m = jnp.maximum(imm.mu0[d], jnp.roll(imm.mu0[d], -1, axis=d))
            strength = m if strength is None else jnp.maximum(strength, m)
        weakest = jnp.min(jnp.where(live, strength, jnp.inf))
        weak_rhs = jnp.max(jnp.where(live & (strength < _WEAK), jnp.abs(rhs0), 0.0))
        return (u, phi, v_star + dv, imp + _matvec(d_imp, dv),
                (iters, res, imbalance * vol, weakest, weak_rhs), per_unit)

    def momentum(u, shp, q):
        if closure is None:
            return rhs(u)
        return rhs(closure(u, immersed(shp, q), h))

    def step(state, control=None):
        ctl = take(control, ("force", "gait"), "deforming-body step")
        push = None if "force" not in ctl else vector(ctl["force"], force.shape[0], "force", "deforming-body step")
        u, phi, xc, q, q_prev, orientation, t = state[:7]
        rate = None
        if "gait" in ctl:
            rate = jnp.asarray(ctl["gait"], dtype=jnp.asarray(t).dtype)
            if rate.shape != jnp.shape(t):
                raise ValueError(f"deforming-body step: control 'gait' needs the shape of the gait state "
                                 f"{jnp.shape(t)}, got {rate.shape}")
        if influence is not None:
            ext = state[7]
            store, solve1 = ext["inf"], influence.stage1_solves(ext["k"])
        else:
            store, solve1 = None, True
        zq = jnp.zeros_like(q)
        shp0 = shape(xc, orientation, t, rate)
        f1 = tuple(a + dt * b for a, b in zip(u, momentum(u, shp0, q)))
        v1_star = 2.0 * q - q_prev if influence is not None and influence.predict else q
        u1, phi1, q1, imp1, st1, x1 = stage(f1, f1, None, 1.0, zq, shp0, v1_star, q, shp0.mass, zq, phi,
                                            store, solve1, push)
        frame0 = q - shp0.correction                    # velocity of the body frame at t_n
        xc1 = tuple(c + dt * frame0[k] for k, c in enumerate(xc))
        orientation1 = body.advance(orientation, frame0[n:], dt)
        t1 = t + dt if rate is None else t + dt * rate
        shp1 = shape(xc1, orientation1, t1, rate)
        r1 = momentum(u1, shp1, q1)
        w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
        if corrector == "remix":
            f_in, base, coef, q_base, v2_star = w, None, 1.0, zq, q1
        else:
            f_in = tuple(a + dt * c for a, c in zip(u, r1))
            base, coef, q_base = tuple(0.5 * a for a in u1), 0.5, 0.5 * q1
            v2_star = 2.0 * q1 - q
        solve2 = True if influence is None else influence.stage2_solves(ext["k"])
        u2, phi2, v2, imp2, st2, x2 = stage(f_in, w, base, coef, q_base, shp1, v2_star, q,
                                            shp0.mass, 0.5 * imp1, 0.5 * phi1, x1, solve2, push)
        q2 = q_base + coef * v2
        frame = 0.5 * (frame0 + q2 - shp1.correction)  # trapezoidal frame velocity over the step
        xc_next = tuple(c + dt * frame[k] for k, c in enumerate(xc))
        orientation_next = body.advance(orientation, frame[n:], dt)
        new = (u2, 2.0 * phi2, xc_next, q2, q, orientation_next, t1)
        if influence is not None:
            new = new + (dict(ext, k=ext["k"] + 1, inf=x2),)
        if not diagnostics:
            return new
        info = {"cg_iterations": jnp.stack([st1[0], st2[0]]),
                "cg_residual": jnp.stack([st1[1], st2[1]]),
                "net_source": jnp.stack([st1[2], st2[2]]),
                "weakest_cell": jnp.stack([st1[3], st2[3]]),
                "weak_rhs": jnp.stack([st1[4], st2[4]]),
                "correction": jnp.stack([shp0.correction, shp1.correction]),
                "frame_velocity": frame,
                "extent": jnp.maximum(shp0.extent, shp1.extent),
                "momentum": jnp.stack([vol * ops.fixed_sum(c) for c in u2])}
        return new, info

    step.controls = {"force": (int(force.shape[0]),), "gait": "the shape of the gait state"}
    return step
