"""M-CG: the CG stagnation guard of the float64 cycle, layers 2 and 3.

A tolerance below the round-off floor (1e-20) makes every float64 solve stagnate. With the default ``accept`` (100)
its best residual is far above 100 * tol: layer 3 (the run stops with CGStagnation). With a large ``accept`` (tests
only) the best iterate is accepted: layer 2. Device and reference layer must agree on the layer (CG-c); the iterate
returned by layer 2 must equal the iterate of the same solve stopped at ``maxiter = best_iter`` bit for bit; a solve
that converges must not change at all; the partitions of a FlowGroup3D log the same decisions as one Flow3D (CG-d).
Needs the CUDA extensions and a GPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import poisson3d_lockstep, bounded_step3d
from fluidcraft.cuda import step3d as c3  # noqa: E402
from fluidcraft.cuda import poisson3d as p3  # noqa: E402
from fluidcraft.cuda.cg_guard import CGStagnation  # noqa: E402
from fluidcraft.ref import poisson as rp  # noqa: E402

gpu = pytest.mark.skipif(not (p3.available() and c3.available()), reason="CUDA extensions or GPU missing")
# Partitioned solves (Config::part, the multi-GPU path) run on the streaming fine level only; where the solver takes its
# generic fine level (less shared memory per block, or FLUIDCRAFT_POISSON3D_FALLBACK=1) they refuse, and these tests skip.
PARTS_REASON = "partitioned solves need the streaming fine level, which this GPU (or FLUIDCRAFT_POISSON3D_FALLBACK) does not run"


def _streaming_only():
    if any(p3.fine_level(t) == "generic" for t in (np.float32, np.float64)):
        pytest.skip(PARTS_REASON)

FLOOR_TOL = 1e-20
BIG_ACCEPT = 1e12


def _problem(shape=(32, 32, 32)):
    mu, h = poisson3d_lockstep.weights(shape, "sphere")
    return mu, h, poisson3d_lockstep.right_hand_side(mu, h)


# ---------------------------------------------------------------- p3d solve against the reference (CG-c)

@gpu
@pytest.mark.parametrize("accept,layer", [(100.0, 3), (BIG_ACCEPT, 2)])
def test_solve_layers_match_the_reference(accept, layer):
    mu, h, rhs = _problem()
    dev = p3.Poisson3D(mu, h, mg_dtype=np.float64, tol=FLOOR_TOL, maxiter=400, cg=(20, accept))
    x, k, rel = dev.solve(rhs)
    log = dev.cg_log()
    assert len(log) == 1, log
    ev = log[0]
    assert ev["stop"] in (1, 2) and ev["accepted"] == (layer == 2), ev
    _, kr, _, info = rp.solve_weighted_guarded(jnp.asarray(rhs), tuple(jnp.asarray(m) for m in mu), h, tol=FLOOR_TOL,
                                               maxiter=400, stag_k=20, accept=accept)
    assert int(info["stop"]) in (1, 2) and bool(info["accepted"]) == (layer == 2), info
    print("device", ev, "reference", {k_: float(v) for k_, v in info.items()}, int(kr))
    if layer == 2:
        assert rel == pytest.approx(ev["best_relres"], rel=1e-12)


@gpu
def test_layer2_returns_the_best_iterate_bit_for_bit():
    mu, h, rhs = _problem()
    dev = p3.Poisson3D(mu, h, mg_dtype=np.float64, tol=FLOOR_TOL, maxiter=400, cg=(20, BIG_ACCEPT))
    x, _, _ = dev.solve(rhs)
    ev = dev.cg_log()[0]
    assert ev["accepted"] and ev["best_iter"] < ev["iters"], ev
    cut = p3.Poisson3D(mu, h, mg_dtype=np.float64, tol=FLOOR_TOL, maxiter=ev["best_iter"], cg=(20, BIG_ACCEPT),
                       hier=dev.hier)
    xc, kc, _ = cut.solve(rhs)
    assert kc == ev["best_iter"]
    assert np.array_equal(x, xc)


@gpu
def test_a_converging_solve_is_unchanged():
    mu, h, rhs = _problem()
    on = p3.Poisson3D(mu, h, mg_dtype=np.float64, tol=1e-10, cg=(20, 100.0))
    off = p3.Poisson3D(mu, h, mg_dtype=np.float64, tol=1e-10, cg=(0, 100.0), hier=on.hier)
    xa, ka, ra = on.solve(rhs)
    xb, kb, rb = off.solve(rhs)
    assert on.cg_log() == []
    assert ka == kb and ra == rb and np.array_equal(xa, xb)


@gpu
def test_float32_cycle_has_no_guard():
    mu, h, rhs = _problem()
    dev = p3.Poisson3D(mu, h, mg_dtype=np.float32, tol=FLOOR_TOL, maxiter=50)
    dev.solve(rhs)
    assert dev.cg_log() == [] and "xbest" not in dev.s.names()


# ---------------------------------------------------------------- the solvers (CG-c, CG-c', CG-e)

def _core(**kw):
    grid, bc = bounded_step3d.box_grid("channel"), bounded_step3d.box_bc("channel")
    core = c3.Flow3D(grid, bounded_step3d.NU, bounded_step3d.DT, bc, convection="central", outflow="all", **kw)
    core.set_state(tuple(np.asarray(a) for a in bounded_step3d.initial_state(grid, bc)))
    return core


@gpu
def test_core3d_layer3_stops_the_run():
    core = _core(mg_dtype=np.float64, tol=FLOOR_TOL, maxiter=300)
    with pytest.raises(CGStagnation) as e:
        core.advance(1)
    assert not e.value.state_valid and e.value.events[0]["step"] == 1


@gpu
def test_core3d_layer2_records_every_solve():
    core = _core(mg_dtype=np.float64, tol=FLOOR_TOL, maxiter=300, _cg=(20, BIG_ACCEPT))
    core.advance(2)
    ev = core.cg.events
    assert len(ev) == 4 and all(e["accepted"] for e in ev), ev
    assert [e["step"] for e in ev] == [1, 1, 2, 2] and [e["solve"] for e in ev] == [0, 1, 0, 1]


@gpu
def test_core3d_auto_layer3_keeps_the_state_before_the_step():
    core = _core(tol=FLOOR_TOL, maxiter=300)
    assert core.mg_mode == "auto"
    u0, p0 = core.state()
    with pytest.raises(CGStagnation) as e:
        core.advance(1)
    assert e.value.state_valid
    u1, p1 = core.state()
    assert all(np.array_equal(a, b) for a, b in zip(u0, u1)) and np.array_equal(p0, p1)
    assert core.time_state()["step"] == 0


@gpu
def test_rigid3d_layers():
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D

    def run(**kw):
        grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup("box_heavy")
        dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                      inflow_factor=g, factor_steps=1 if g else 0, mg_dtype=np.float64, tol=FLOOR_TOL, maxiter=300,
                      **kw)
        dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
        return dev

    with pytest.raises(CGStagnation):
        run().advance(1)
    dev = run(_cg=(20, BIG_ACCEPT))
    dev.advance(1)
    ev = dev.cg.events
    # every solve with a nonzero right-hand side stagnates at this tolerance; an influence solve whose right-hand side
    # is zero converges at once and is not logged
    assert ev and all(e["accepted"] and e["step"] == 1 and 0 <= e["solve"] < 2 * (1 + dev.K) for e in ev), ev
    assert len({e["solve"] for e in ev}) == len(ev)


@gpu
def test_deform3d_layers():
    from fluidcraft.cases.bodies import idealized_left_ventricle_3d
    from fluidcraft.cuda.deform3d import Deform3D

    def run(**kw):
        geo = idealized_left_ventricle_3d.geometry("dev")
        t0 = 0.145 * idealized_left_ventricle_3d.T
        dev = Deform3D(geo["grid"], idealized_left_ventricle_3d.NU, idealized_left_ventricle_3d.time_step(geo["h"]), idealized_left_ventricle_3d.conditions(), idealized_left_ventricle_3d.lv_body(geo),
                       eps_cells=idealized_left_ventricle_3d.EPS_CELLS, convection=idealized_left_ventricle_3d.CONVECTION, tol=FLOOR_TOL, maxiter=300,
                       mg_dtype=np.float64, t0=t0, **kw)
        dev.set_state(tuple(np.zeros(geo["grid"].shape) for _ in range(3)), None, t0 - dev.dt, 0)
        return dev

    with pytest.raises(CGStagnation) as e:
        run().advance(1)
    assert not e.value.state_valid
    dev = run(_cg=(20, BIG_ACCEPT))
    dev.advance(1)
    assert dev.cg.events and all(e["accepted"] for e in dev.cg.events)


# ---------------------------------------------------------------- partitions (CG-d)

@gpu
@pytest.mark.parametrize("n,parts", [(64, 2), (128, 4)])
def test_partitions_log_what_one_solver_logs(n, parts):
    _streaming_only()
    from tests.checks import periodic_step3d
    from fluidcraft.ref.grid import Grid

    grid = Grid.periodic_box(n, 3)
    nu, dt = 1.0 / 1600.0, 0.25 * float(grid.h)
    kw = dict(convection="central", tol=FLOOR_TOL, maxiter=200, mg_dtype=np.float64)
    one = c3.Flow3D(grid, nu, dt, (None, None, None), lz=32, plz=32, **kw)
    one.set_state(periodic_step3d.initial_velocity(n))
    with pytest.raises(CGStagnation) as e1:
        one.advance(1)
    g = c3.FlowGroup3D(grid, nu, dt, parts, lz=32, **kw)
    g.set_state(periodic_step3d.initial_velocity(n))
    with pytest.raises(CGStagnation) as eg:  # the partitions' logs are compared inside advance
        g.advance(1)
    key = lambda evs: [(e["step"], e["solve"], e["stop"], e["best_iter"], e["iters"], e["best_relres"]) for e in evs]
    assert key(eg.value.events) == key(e1.value.events)


# ---------------------------------------------------------------- the two tolerance modes (section 6)

def test_cg_modes():
    from fluidcraft.cuda.cg_guard import cg_mode

    assert cg_mode("verify") == {"tol": 1e-10, "accept": 100.0, "mode": "verify"}
    assert cg_mode("compute") == {"tol": 1e-6, "accept": 10.0, "mode": "compute"}
    with pytest.raises(ValueError):
        cg_mode("loose")


@gpu
def test_verify_mode_equals_the_default_and_compute_mode_is_looser():
    import hashlib

    def run(**kw):
        core = _core(mg_dtype=np.float64, **kw)
        core.advance(3)
        u, phi = core.state()
        h = hashlib.sha256()
        for a in tuple(u) + (phi,):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(np.asarray(core.s.history(3), dtype=np.float64).tobytes())
        return core, h.hexdigest()

    base, hb = run()
    ver, hv = run(cg_mode="verify")
    com, _ = run(cg_mode="compute")
    assert hv == hb and ver.tol == base.tol == 1e-10 and ver.cg_accept == base.cg_accept == 100.0
    assert (ver.cg_mode, base.cg_mode, com.cg_mode) == ("verify", "explicit", "compute")
    assert com.tol == 1e-6 and com.cg_accept == 10.0
    hc, hv_ = com.history(3), ver.history(3)
    assert int(hc["iters1"].sum() + hc["iters2"].sum()) < int(hv_["iters1"].sum() + hv_["iters2"].sum())
    assert float(np.max(hc["relres1"])) <= 1e-6 and float(np.max(hc["relres2"])) <= 1e-6
