# Criteria of the operator option `weno3` (slot `convection`)

Written and frozen before the code of the option (`fluidcraft operator freeze weno3`); the gate refuses a
changed file. `criteria.json` holds the numbers; this file says why.

## What the option is

A WENO-type form of QUICK, the default scheme. At a flux point the advected value combines the two two-point
candidates inside QUICK's three-point stencil: the linear extrapolation from the upwind side,
q0 = (3 c - up) / 2, and the midpoint value q1 = (c + dn) / 2. With QUICK's linear weights 1/4 and 3/4 the
combination is QUICK, (6 c + 3 dn - up) / 8. The weights are made nonlinear in the WENO-Z way:
alpha_k = d_k (1 + tau / (beta_k + eps)) with beta0 = (c - up)^2, beta1 = (dn - c)^2, tau = |beta0 - beta1| and
eps = h^2, then normalised. On smooth data tau / (beta_k + eps) is O(h), so the option is QUICK up to an O(h^3)
change of the face value; at a jump the weight of the candidate whose stencil crosses it goes to zero and the face
value stays between its neighbours. Fluxes, advecting velocities and the upwind choice are those of
`ops.make_convection_upwind`, so the scheme is conservative and reads two cells at most along each direction.
eps = h^2 assumes velocities of order one in the units of the grid (the runs here are nondimensional).

## Expected order of accuracy, and where it is measured

- The operator's truncation error on smooth periodic fields: second order, 2.0 +/- 0.1 in the RMS and maximum
  norms on the finest pair (2D 16 to 256 cells, 3D 16 to 64 per 2 pi). The face value is third order; the
  advecting averages and the flux difference keep the operator second order, as for QUICK (measured before the
  option existed: 2.000 and 2.001 in 2D, 1.998 and 1.990 in 3D).
- The same on random manufactured fields drawn by the gate (held out): 2.0 +/- 0.15, because the 3D boxes are
  coarser; 2D and 3D on four grids each (revision 3: on three grids in 3D the WENO weights' coarse-grid error
  stayed in the finest pair on steep fields).
- The periodic step against the exact Taylor-Green (2D) and ABC (3D) solutions: velocity order at least 1.9 (QUICK
  measures 2.2 to 4.3 there, pre-asymptotic), pressure 2.0 +/- 0.1; time order 1.8 to 2.2 by self-convergence.
- A deliberately broken variant (a wrong coefficient in a candidate) must fail the operator order gate.

## Device paths, kernels and tolerances

The 3D step (Step3D, cuda/step3d) takes the option with the scheme code 3; the other device steps refuse its
name, as they refuse upwind1. Lockstep against the reference at the tolerances the existing schemes meet: the
momentum right-hand side within 1e-13 (relative), six steps within 1e-12 in velocity and potential with equal CG
iterations, on the channel and periodic0 boxes of `fluidcraft.bench.d3`, from the fixed and from a held-out random
initial state; two runs bit for bit. No differentiable kernel is added: the reference operator's tangent and
adjoint are checked (JVP against differences within 1e-6, dot-product test within 1e-12).

## What must not change when the option is off

Every existing key of `ops.CONVECTION`, the default and every existing device code path give the same bits; the
full suite on an H200 reproduces the baseline of the base commit (1187 passed, 8 skipped with the same
reasons) plus the new tests of tests/suite/test_weno3.py and tests/suite/test_operator_gate.py.

## Affected catalogue entries and what counts as a regression

Quick runs (`certify --quick`) of the entries whose runs take the default scheme pass with the option on and off:
b13.B13, b2.B2, b3.B3, b18.B18, b22.B22, xc.XC1, xc3z.XC3. One full-size held-out run: the Strouhal number of the
fixed cylinder at Re 100, D/h 16, blockage 1.25% (`b18`), inside the catalogue's source range 0.162 to 0.167. A
value outside the range is a miss; the gate then fails until a person signs it. Cost per step is recorded, not
judged.

Revision 2 (signed by the project owner): the run of the full-size regression is the catalogue's recorded setup,
the inflow 20 D upstream and 300 time units (`case=fixed,d=16,height=80,lu=20,coarse=16,tfixed=300`), on which the
central scheme reproduces the catalogue's value. The first run line (inflow 10 D upstream, 150 time units) was not
that setup: there `weno3` gave 0.1681 and failed the gate, and the central scheme gave 0.1693 on the same line.
