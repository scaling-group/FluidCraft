"""K1: the whole BDIM step in CUDA (``fluidcraft.cuda.Flow2D``) on B10 (Turek-Hron CFD3, BDIM, bounded
channel: inflow, convective outflow, no-slip walls).

* ``K1L``: CFD3 from the impulsive start to t_end with the CUDA step, per variant of :data:`VARIANTS` (the CG
  tolerance is the knob): wall clock of the whole run, CG iterations, and the drag and lift statistics against
  TH06.

The B10 set-up (:func:`channel_case`), the reference march (:func:`reference_channel`), the CUDA march
(:func:`cuda_channel`) and their comparison (:func:`compare`) serve the tests; :data:`VARIANTS` is shared with the
batched environments.
"""

from __future__ import annotations

import functools
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.boundary import make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.flows import schaefer_turek_2d, turek_hron_cfd_2d
from fluidcraft.cases.common import convection_scheme as _conv

# The 2D fixed-body device step has the central convection scheme only (``fluidcraft.cuda.Flow2D``), so
# this bench names it: for the device, and for the reference step,
# the pressure and the right-hand sides beside it.
CONVECTION = "central"
FP64_TOL = 1e-10       # relative difference of the float64 path to the reference (task K1)
FP32_TOL = 1e-9        # float32 V-cycle: within the solve tolerance


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b)) / (scale if scale > 0.0 else 1.0))


# --------------------------------------------------------------------------- B10 channel

def channel_case(level: int, case: str = "CFD3"):
    """Grid, boundary conditions, immersion, time step, initial state and own masks of B10."""
    ubar = turek_hron_cfd_2d.CASES_UBAR[case]
    um = 1.5 * ubar
    grid = turek_hron_cfd_2d.make_grid(level)
    h = grid.h
    bc = schaefer_turek_2d.boundary_conditions(um)
    dt = min(schaefer_turek_2d.DIFFUSION_SAFETY * h * h / (4.0 * turek_hron_cfd_2d.NU), schaefer_turek_2d.CFL * h / um)
    imm = measure(grid, turek_hron_cfd_2d.body_sdf, schaefer_turek_2d.at_rest, turek_hron_cfd_2d.EPS_CELLS)
    fill = make_fill(grid, bc)
    u0 = fill(turek_hron_cfd_2d.initial_velocity(grid, ubar, perturb=(case == "CFD3")))
    dtype = u0[0].dtype
    own_f = tuple(jnp.asarray(turek_hron_cfd_2d.body_sdf(grid.faces(d))[0] < turek_hron_cfd_2d.OWN_MARGIN, dtype=dtype)
                  for d in range(grid.ndim))
    own_c = jnp.asarray(turek_hron_cfd_2d.body_sdf(grid.centres())[0] < turek_hron_cfd_2d.OWN_MARGIN, dtype=dtype)
    return {"grid": grid, "bc": bc, "imm": imm, "dt": dt, "u0": u0, "own": (own_f, own_c),
            "nu": turek_hron_cfd_2d.NU, "level": level, "case": case}


def reference_channel(setup: dict, nsteps: int) -> dict:
    """The reference march of :func:`fluidcraft.cases.flows.turek_hron_cfd_2d.simulate` (BDIM) for ``nsteps`` steps."""
    grid, bc, imm, dt = setup["grid"], setup["bc"], setup["imm"], setup["dt"]
    h = grid.h
    step = make_bounded_immersed_step(grid, setup["nu"], dt, bc, convection=CONVECTION)
    own_f, own_c = setup["own"]
    vol = h ** grid.ndim

    def pressure_part(mu, phi):
        out = []
        for j in range(grid.ndim):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(grid.ndim))
            out.append(vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
        return jnp.stack(out)

    def impulse(mu, f, mixed, phi):
        mix_part = jnp.stack([vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j])) for j in range(grid.ndim)])
        return mix_part + pressure_part(mu, phi)

    def march(u0, phi0, imm):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body(carry, _):
            u, phi = carry
            u, phi, st = step(u, phi, imm, precond)
            q = 0.5 * impulse(mu, st["f1"], st["mixed1"], st["phi1"]) \
                + impulse(mu, st["w"], st["mixed2"], st["phi2"])
            return (u, phi), {"force": -q / dt, "iterations": st["iterations"]}

        (u, phi), hist = jax.lax.scan(body, (u0, phi0), None, length=nsteps)
        return u, phi, hist

    phi0 = jnp.zeros(grid.shape, dtype=setup["u0"][0].dtype)
    start = time.perf_counter()
    run = jax.jit(march).lower(setup["u0"], phi0, imm).compile()
    compile_s = time.perf_counter() - start
    start = time.perf_counter()
    u, phi, hist = jax.block_until_ready(run(setup["u0"], phi0, imm))
    seconds = time.perf_counter() - start
    out = {"u": tuple(np.asarray(c) for c in u), "phi": np.asarray(phi),
           "force": np.asarray(hist["force"]), "iterations": np.asarray(hist["iterations"]),
           "seconds": seconds, "compile_seconds": compile_s}
    return out


def _tail_level(opts):
    return ("auto", opts["tail_max"]) if opts and "tail_max" in opts else "auto"


def cuda_channel(setup: dict, nsteps: int, mg_dtype=np.float64, options=None, envs: int = 1,
                 tail_level=None, tol=None):
    """March the CUDA step. ``tol`` defaults to the variant's ``tol`` option, else 1e-10
    (Flow2D drops option keys it does not know, so the tolerance must be passed here)."""
    tail_level = _tail_level(options) if tail_level is None else tail_level
    tol = (options or {}).get("tol", 1e-10) if tol is None else tol
    from fluidcraft.cuda import Flow2D as _Flow2D

    Flow2D = functools.partial(_Flow2D, convection=CONVECTION)

    s = Flow2D(setup["grid"], setup["imm"], setup["nu"], setup["dt"], bc=setup["bc"],
                   own=setup["own"], mg_dtype=mg_dtype, options=options, envs=envs,
                   tail_level=tail_level, tol=tol)
    s.set_state(setup["u0"])
    start = time.perf_counter()
    s.advance(nsteps)
    s.synchronize()
    seconds = time.perf_counter() - start
    u, phi = s.state()
    _, iters = s.history()
    return {"solver": s, "u": tuple(c[0] for c in u), "phi": phi[0], "force": s.forces()[:, 0, :],
            "iterations": iters[:, 0, :], "seconds": seconds, "describe": s.describe()}


def compare(ref: dict, cud: dict) -> dict:
    du = max(_rel(cud["u"][d], ref["u"][d]) for d in range(len(ref["u"])))
    dphi = _rel(cud["phi"], ref["phi"])
    df = max(_rel(cud["force"][:, j], ref["force"][:, j]) for j in range(ref["force"].shape[1]))
    it_ref, it_cud = ref["iterations"], cud["iterations"]
    return {"u_rel": du, "phi_rel": dphi, "force_rel": df,
            "iterations_equal": bool(np.array_equal(it_ref, it_cud)),
            "iterations_mismatch": int(np.sum(it_ref != it_cud)),
            "iterations_ref_mean": float(np.mean(it_ref)), "iterations_cuda_mean": float(np.mean(it_cud)),
            "force_final_ref": [float(v) for v in ref["force"][-1]],
            "force_final_cuda": [float(v) for v in cud["force"][-1]]}


# --------------------------------------------------------------------------- variants

VARIANTS = {
    # name: (mg dtype, options); each row adds one trick to the one above it
    "base_host": (np.float64, {"graph": 0, "fused": 0, "mg_fused": 0, "tail": 0}),
    "base_graph": (np.float64, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 0}),
    "base_graph_f32": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 0}),
    "base_graph_f32_tail": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1}),
    "base_graph_f64_tail": (np.float64, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1}),
    "base_graph_f32_tail_pdl": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1, "pdl": 1}),
    "mgfused_f64": (np.float64, {"graph": 1, "fused": 0, "mg_fused": 1, "tail": 0}),
    "mgfused_f64_tail": (np.float64, {"graph": 1, "fused": 0, "mg_fused": 1, "tail": 1}),
    "mgfused_f32": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 1, "tail": 0}),
    "mgfused_f32_tail": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 1, "tail": 1}),
    "mgfused_f32_tail_host": (np.float32, {"graph": 0, "fused": 0, "mg_fused": 1, "tail": 1}),
    "fused_f64": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 0}),
    "fused_f64_tail": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1}),
    "fused_f32": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 0}),
    "fused_f32_tail": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1}),
    "fused_f64_tail_pdl": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1}),
    "fused_f32_tail_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1}),
    # the tail from the first level with at most 512 cells (B10 level 2: 48 x 8 instead of 96 x 16)
    "fused_f32_tail512_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                           "tail_max": 512}),
    # levels 2 and below in one 16-block cluster (shared memory, DSMEM halos), tail at <= 512 cells
    "cluster2_f32": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "cluster": 2, "tail_max": 512}),
    "cluster2_f32_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "cluster": 2, "pdl": 1,
                                      "tail_max": 512}),
    "cluster2_f64": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "cluster": 2, "tail_max": 512}),
    # the whole V-cycle below the finest level in the cluster
    "cluster1_f32_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "cluster": 1, "pdl": 1,
                                      "tail_max": 512}),
    # looser CG tolerances (the reference and K1 use 1e-10): the speed/accuracy trade-off
    "cluster2_f32_pdl_tol1e-8": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "cluster": 2,
                                              "pdl": 1, "tail_max": 512, "tol": 1e-8}),
    "cluster2_f32_pdl_tol1e-6": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "cluster": 2,
                                              "pdl": 1, "tail_max": 512, "tol": 1e-6}),
    # the baseline with the uniform stencil on the Galerkin levels (same bits)
    "base_graph_f32_tail_pdl_uni": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1, "pdl": 1,
                                                 "uniform": 1}),
    # fused stage kernels with the baseline V-cycle and CG
    "fstage_f32_tail_pdl_uni": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 0, "tail": 1, "pdl": 1,
                                             "uniform": 1}),
    # hybrid: tile kernels on the finest level (with the CG updates folded in), baseline
    # kernels with the uniform stencil on the Galerkin levels, the tail
    "hybrid_f32_tail_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                         "uniform": 1, "tiles": 1}),
    "hybrid_f64_tail_pdl": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                         "uniform": 1, "tiles": 1}),
    "hybrid_f32_tail_pdl_tol1e-6": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                                 "uniform": 1, "tiles": 1, "tol": 1e-6}),
    # the same without the uniform stencil: the flag load before the coefficient loads adds a
    # dependent memory round trip to every Galerkin kernel (2.4 -> 2.7 us)
    "hybrid_nu_f32_tail_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1, "tiles": 1}),
    "hybrid_nu_f64_tail_pdl": (np.float64, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1, "tiles": 1}),
    "hybrid_nu_f32_tail_pdl_tol1e-8": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                                    "tiles": 1, "tol": 1e-8}),
    "hybrid_nu_f32_tail_pdl_tol1e-6": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                                    "tiles": 1, "tol": 1e-6}),
    "hybrid_nu_f32_tail_pdl_tol1e-4": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1,
                                                    "tiles": 1, "tol": 1e-4}),
    # the best baseline at looser CG tolerances (K1 and the reference use 1e-10)
    "base_graph_f32_tail_pdl_tol1e-8": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1, "pdl": 1,
                                                     "tol": 1e-8}),
    "base_graph_f32_tail_pdl_tol1e-6": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1, "pdl": 1,
                                                     "tol": 1e-6}),
    "base_graph_f32_tail_pdl_tol1e-4": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1, "pdl": 1,
                                                     "tol": 1e-4}),
}


def _same_state(a: dict, b: dict) -> bool:
    """Bitwise equality of two CUDA marches: velocity, potential, force history, iterations."""
    same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a["u"], b["u"]))
    same = same and np.array_equal(np.asarray(a["phi"]), np.asarray(b["phi"]))
    same = same and np.array_equal(np.asarray(a["force"]), np.asarray(b["force"]))
    return bool(same and np.array_equal(np.asarray(a["iterations"]), np.asarray(b["iterations"])))


def long_run(quick: bool = False) -> dict:
    """K1L: B10 CFD3 from the impulsive start to t_end with the CUDA step, per variant (the CG
    tolerance is the knob): wall clock of the whole run, CG iterations, and the drag and lift
    statistics of b10.analyse_periodic against TH06. The time step is b10.simulate's
    (t_end split into whole steps no longer than the limit), so the statistics compare with
    the reference layer's B10 runs."""
    level = -1 if quick else int(os.environ.get("FLUIDCRAFT_K1L_LEVEL", "2"))
    t_end = 0.2 if quick else float(os.environ.get("FLUIDCRAFT_K1L_T", "10.0"))
    names = os.environ.get("FLUIDCRAFT_K1L_VARIANTS", "base_graph_f32_tail_pdl base_graph_f32_tail_pdl_tol1e-6 "
                           "base_graph_f32_tail_pdl_tol1e-4").split()
    setup = channel_case(level)
    grid = setup["grid"]
    nsteps = math.ceil(t_end / setup["dt"])
    dt = t_end / nsteps
    from fluidcraft.cuda import Flow2D as _Flow2D

    Flow2D = functools.partial(_Flow2D, convection=CONVECTION)

    ref = turek_hron_cfd_2d.REFERENCE["CFD3"]
    out = {"case": "K1L", "level": level, "shape": list(grid.shape), "t_end": t_end, "steps": nsteps, "dt": dt,
           "reference_TH06": ref, "variants": {}, "passed": True}
    zero = np.zeros(grid.shape)
    for name in names:
        dtype, opts = VARIANTS[name]
        try:
            s = Flow2D(grid, setup["imm"], setup["nu"], dt, bc=setup["bc"], own=setup["own"], mg_dtype=dtype,
                           options=opts, tail_level=_tail_level(opts), tol=opts.get("tol", 1e-10))
            s.set_state(setup["u0"], zero)
            s.advance(1)                     # builds the graph; not part of the run
            s.synchronize()
            s.set_state(setup["u0"], zero)
            s.clear_history()
            start = time.perf_counter()
            done = 0
            while done < nsteps:
                n = min(2000, nsteps - done)
                s.advance(n)
                done += n
            s.synchronize()
            seconds = time.perf_counter() - start
            force = s.forces(turek_hron_cfd_2d.RHO_PAPER)[:, 0, :]
            _, iters = s.history()
            sim = {"t": dt * (np.arange(nsteps) + 0.5), "drag": force[:, 0], "lift": force[:, 1], "dt": dt}
            stats = turek_hron_cfd_2d.analyse_periodic(sim)
            per_period = stats.pop("per_period", None)
            row = {"seconds": seconds, "ms_per_step": 1e3 * seconds / nsteps,
                   "iterations_mean": float(np.mean(iters)), "statistics": stats,
                   "relative_to_TH06": {k: (stats[k] - v) / abs(v) for k, v in ref.items() if k in stats},
                   "finite": bool(np.all(np.isfinite(force))), "describe": s.describe(),
                   "periods": len(per_period or [])}
            u, _ = s.state()
            row["u_final_max"] = float(max(np.max(np.abs(c)) for c in u))
            out["variants"][name] = row
            out.setdefault("_states", {})[name] = tuple(np.asarray(c[0]) for c in u)
        except Exception as ex:
            out["variants"][name] = {"error": f"{type(ex).__name__}: {ex}"}
    # final velocity of each variant relative to the first one's (the tightest tolerance first)
    states = out.pop("_states", {})
    if states:
        first = next(iter(states.values()))
        for name, u in states.items():
            out["variants"][name]["u_final_rel_to_first"] = max(_rel(u[d], first[d]) for d in range(len(u)))
    return out


CASES = {"K1L": long_run}


@_conv.entry
def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.step2d_lockstep")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=2, default=float)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
