"""The 3D core's step driver and buffer modes (``cuda/step3d``) on the all-periodic box
(:class:`fluidcraft.cuda.step3d.Flow3D` without bounded sides).

Needs the extension ``_fluidcraft_step3d`` and a GPU (skipped otherwise). The recipe must record the
launches of the step before C1 in their order; the staged buffers and the host-driven step must give
the state of the production buffers and of the step graph bit for bit; the stage fields must be what
their names say.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.checks import periodic_step3d
from fluidcraft.cuda import step3d as c3
from fluidcraft.ref.grid import Grid

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")

N = 32
STEPS = 6


def _make(geometry, cycle="f64", policy="adaptive", tol=1e-10, warm="extrapolate", imm=None, hier=None, fuse=0, **kw):
    grid = Grid.periodic_box(N, 3)
    dt = 0.25 * grid.h / periodic_step3d.U_REF if policy == "fixed" else 0.0
    st = c3.Flow3D(grid, periodic_step3d.NU, dt, (None, None, None), policy=policy,
                   coef=1.0 if policy == "adaptive" else 0.25, tol=tol,
                   mg_dtype=np.float64 if cycle == "f64" else np.float32, imm=imm if geometry == "sphere" else None,
                   _hier=hier, warm=warm, fuse=bool(fuse), **kw)
    return st


def _run(st, u0, steps=STEPS):
    st.set_state(u0)
    st.advance(steps)
    u, phi = st.state()
    hist = st.history(steps)
    return {"hash": periodic_step3d.state_hash(u, phi), "time": st.time_state(),
            "hist": {k: np.asarray(v).tobytes() for k, v in hist.items()}}


def _same(a, b):
    return a["hash"] == b["hash"] and a["time"] == b["time"] and a["hist"] == b["hist"]


@gpu
def test_recipe_records_the_launches_of_the_step_in_order():
    imm = periodic_step3d.sphere_immersion(N)
    st = _make("sphere", imm=imm)
    names = [line.split("/")[-1] for line in st.recipe()]
    assert names == ["dt", "warm_coef", "predict1", "band1", "cg_init1", "cg_solve", "project1",
                     "predict2", "band2", "cg_init2", "cg_solve", "project2", "step_end"]
    assert [nm for nm, _, _ in st.s.kernel_bench(1)] == [n for n in names if n != "cg_solve"]
    points = [line.split(":")[0] for line in st.recipe()]
    assert points[:2] == ["pre-step", "pre-step"] and points[-1] == "post-step"
    assert points[2:7] == ["flow 1 candidate", "flow 1 immerse", "flow 1 elliptic-start", "flow 1 elliptic-solve",
                           "flow 1 project"]
    box = _make("box", warm="reference", policy="fixed", fuse=1)
    assert [line.split("/")[-1] for line in box.recipe()] == ["predict_cg1", "cg_solve", "project1", "predict_cg2",
                                                               "cg_solve", "project2", "step_end"]


@gpu
@pytest.mark.parametrize("geometry,cycle,warm", [("sphere", "f64", "extrapolate"), ("sphere", "f32", "reference"),
                                                 ("box", "f64", "extrapolate")])
def test_staged_buffers_give_the_production_bits(geometry, cycle, warm):
    imm = periodic_step3d.sphere_immersion(N) if geometry == "sphere" else None
    tol = 1e-10 if cycle == "f64" else 1e-6
    prod = _make(geometry, cycle, tol=tol, warm=warm, imm=imm)
    u0 = periodic_step3d.initial_state(N, geometry)
    a = _run(prod, u0)
    staged = _make(geometry, cycle, tol=tol, warm=warm, imm=imm, hier=prod.hier, buffers="staged")
    b = _run(staged, u0)
    assert _same(a, b)
    # the stage fields of the last step
    sf = staged.stages()
    u, phi = staged.state()
    for d in range(3):
        assert np.array_equal(sf["u2"][d], u[d])
        assert np.array_equal(sf["u1"][d], prod.s.get_f64(f"v{d}", [N, N, N]))
        assert np.array_equal(sf["mixed2"][d], prod.s.get_f64(f"f{d}", [N, N, N]))
    assert np.array_equal(2.0 * sf["phi2"], phi)
    assert np.array_equal(sf["phi1"], prod.s.get_f64("x1", [N, N, N]))
    # the mixing changes the band faces only
    if imm is None:
        for d in range(3):
            assert np.array_equal(sf["mixed1"][d], sf["f1"][d])
            assert np.array_equal(sf["mixed2"][d], sf["w"][d])
    else:
        band = c3.band_of(imm, (N, N, N))
        for d in range(3):
            off = np.ones(N ** 3, dtype=bool)
            off[band["idx"][band["comp"] == d]] = False
            assert np.array_equal(sf["mixed1"][d].ravel()[off], sf["f1"][d].ravel()[off])
            assert np.array_equal(sf["mixed2"][d].ravel()[off], sf["w"][d].ravel()[off])
            assert not np.array_equal(sf["mixed1"][d], sf["f1"][d])


@gpu
@pytest.mark.parametrize("geometry,cycle,fuse", [("sphere", "f32", 0), ("sphere", "f64", 0), ("box", "f64", 1)])
def test_host_driven_step_gives_the_graph_bits(geometry, cycle, fuse):
    imm = periodic_step3d.sphere_immersion(N) if geometry == "sphere" else None
    tol = 1e-10 if cycle == "f64" else 1e-6
    graph = _make(geometry, cycle, tol=tol, imm=imm, fuse=fuse)
    u0 = periodic_step3d.initial_state(N, geometry)
    a = _run(graph, u0)
    host = _make(geometry, cycle, tol=tol, imm=imm, hier=graph.hier, fuse=fuse, host=True)
    b = _run(host, u0)
    assert _same(a, b)
    # run_until on the host path stops where the graph's does
    graph.set_state(u0)
    host.set_state(u0)
    assert graph.run_until(0.05) == host.run_until(0.05)
    assert periodic_step3d.state_hash(*graph.state()) == periodic_step3d.state_hash(*host.state())


@gpu
def test_staged_buffers_refuse_the_fused_predictor():
    with pytest.raises(Exception, match="fuse needs the production buffers"):
        _make("box", fuse=1, buffers="staged")
