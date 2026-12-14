"""K-IB2: what the 3D core exports for the marker-IB coupler.

Needs the extension ``_fluidcraft_step3d`` and a GPU (skipped otherwise). The exports against the reference
(``fluidcraft.ref.poisson.weighted_operator``, ``fluidcraft.ref.ops``), the V-cycle export against the existing host
interface bit for bit, and the hand-over point ``module_solve`` (a module recording the projection's own CG gives
the flow's bits). The bitwise check of the step without markers (K-IB-5: D1, D2, the 3D-1Z grid with a BDIM body)
is the hash job of section 10.3.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.checks import bounded_step3d
from fluidcraft.cuda import step3d as c3
from fluidcraft.ref import boundary as bd
from fluidcraft.ref import ops
from fluidcraft.ref.poisson import dead_cells, weighted_operator

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def _core(cycle=np.float64, compatible=False, body="sphere", **kw):
    grid, bc = bounded_step3d.box_grid("channel"), bounded_step3d.box_bc("channel")
    imm = bounded_step3d.body_immersion(grid, body)
    core = c3.Flow3D(grid, bounded_step3d.NU, bounded_step3d.DT, bc, imm=imm, mg_dtype=cycle, compatible=compatible, **kw)
    mu = tuple(np.asarray(m) for m in bd.poisson_weights(imm, grid))
    return core, grid, mu


def _random(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape)


@gpu
def test_apply_is_the_reference_operator():
    core, grid, mu = _core()
    ext = c3.extension()
    x = _random(core.shape, 1)
    y = np.asarray(ext.projection_apply(core.s, x.ravel())).reshape(core.shape)
    dead = np.asarray(dead_cells(mu))
    ref = -np.asarray(weighted_operator(mu, grid.h)(x))  # K = -D(mu G .) on the live cells
    scale = float(np.max(np.abs(ref[~dead])))
    assert float(np.max(np.abs(y[~dead] - ref[~dead]))) <= 1e-14 * scale
    assert np.all(y[dead] == 0.0)


@gpu
@pytest.mark.parametrize("cycle", [np.float64, np.float32])
def test_vcycle_is_the_host_vcycle_bit_for_bit(cycle):
    core, _, mu = _core(cycle=cycle)
    ext = c3.extension()
    dead = np.asarray(dead_cells(mu))
    r = np.where(dead, 0.0, _random(core.shape, 2)).ravel()
    z_host = np.asarray(ext.projection_vcycle_host(core.s, r))
    z = np.asarray(ext.projection_vcycle(core.s, r))
    z_again = np.asarray(ext.projection_vcycle(core.s, r))
    assert np.all(np.isfinite(z)) and float(np.max(np.abs(z))) > 0.0
    assert z.tobytes() == z_host.tobytes()
    assert z.tobytes() == z_again.tobytes()


@gpu
def test_live_mean_is_removed():
    core, _, mu = _core(compatible=True)
    ext = c3.extension()
    live = ~np.asarray(dead_cells(mu))
    v = _random(core.shape, 3) + 0.7
    out = np.asarray(ext.projection_live_mean(core.s, v.ravel())).reshape(core.shape)
    ref = v - v[live].mean()
    assert float(np.max(np.abs(out[live] - ref[live]))) <= 1e-14 * float(np.max(np.abs(ref[live])))
    assert abs(float(out[live].mean())) <= 1e-14


@gpu
def test_divergence_and_gradient_are_the_reference():
    core, grid, mu = _core()
    ext = c3.extension()
    n = int(np.prod(core.shape))
    u = tuple(_random(core.shape, 10 + d) for d in range(3))
    core.set_state(u)
    div = np.asarray(ext.projection_divergence(core.s, "u", n)).reshape(core.shape)
    ref = np.asarray(ops.divergence(u, grid.h))
    dead = np.asarray(dead_cells(mu))
    ref = np.where(dead, 0.0, ref)  # a bounded grid: zero on the dead cells, as cg_init
    assert float(np.max(np.abs(div - ref))) <= 1e-14 * float(np.max(np.abs(ref)))

    phi = _random(core.shape, 20)
    ext.projection_gradient(core.s, phi.ravel(), "u")
    got = [np.asarray(core.s.get_f64(f"u{d}", list(core.shape))) for d in range(3)]
    want = [np.asarray(m) * np.asarray(g) for m, g in zip(mu, ops.gradient(phi, grid.h))]
    scale = max(float(np.max(np.abs(w))) for w in want)
    assert max(float(np.max(np.abs(a - b))) for a, b in zip(got, want)) <= 1e-14 * scale


@gpu
def test_module_solve_hand_over_gives_the_flow_bits():
    ext = c3.extension()
    base, _, _ = _core()
    own, _, _ = _core(module_solve=True, prepare=False)
    ext.add_ib_solve_module(own.s, own.tol)
    own.prepare()
    names = [line.split(": ")[-1] for line in own.recipe()]
    assert "ib_solve/cg_solve" in names and "projection/cg_solve" not in names
    u0 = bounded_step3d.initial_state(bounded_step3d.box_grid("channel"), bounded_step3d.box_bc("channel"))
    for core in (base, own):
        core.set_state(tuple(np.asarray(a) for a in u0))
        core.advance(5)
    ub, pb = base.state()
    uo, po = own.state()
    assert bounded_step3d.state_hash(ub, pb) == bounded_step3d.state_hash(uo, po)
    hb, ho = base.history(5), own.history(5)
    assert all(np.asarray(hb[k]).tobytes() == np.asarray(ho[k]).tobytes() for k in hb)
