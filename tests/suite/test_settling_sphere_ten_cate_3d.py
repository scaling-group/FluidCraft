"""B11b (ten Cate et al. 2002 settling sphere) and the gravity option of the rigid coupling."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import settling_sphere_ten_cate_3d, cylinder_added_mass_2d
from fluidcraft.ref.bdim import kern0
from fluidcraft.ref.free_body import Gravity, RigidBody, Walls, make_coupled_step
from fluidcraft.ref.grid import Grid


# --------------------------------------------------------------------------- the case definition

def test_abraham_law_reproduces_table_one():
    """u_inf from eq. (1) with g = 9.81 rounds to the printed u_inf, Re and St of Table I."""
    for fluid, p in settling_sphere_ten_cate_3d.FLUIDS.items():
        u = settling_sphere_ten_cate_3d.u_infinity(fluid)
        re = p["rho_f"] * u * settling_sphere_ten_cate_3d.DIAMETER / p["mu"]
        st = re * settling_sphere_ten_cate_3d.RHO_S / p["rho_f"] / 9.0
        assert abs(u - p["u_inf_table"]) <= 0.0005, (fluid, u)
        assert abs(re - p["re"]) <= 0.05, (fluid, re)
        assert abs(st - p["st"]) <= 0.005, (fluid, st)


def test_release_position_and_padding():
    for d_cells, shape in ((8, (60, 60, 96)), (12, (88, 88, 144)), (16, (112, 112, 176))):
        st = settling_sphere_ten_cate_3d.configure("E1", d_cells)
        assert st["shape"] == shape
        assert min(st["pad_cells"]) >= settling_sphere_ten_cate_3d.PAD_CELLS
        coarsest = [settling_sphere_ten_cate_3d._coarsest(n) for n in shape]
        assert math.prod(coarsest) <= settling_sphere_ten_cate_3d.DENSE_MAX
        gap = st["centre"][2] - settling_sphere_ten_cate_3d.RADIUS - st["z_floor"]
        assert abs(gap / settling_sphere_ten_cate_3d.DIAMETER - 8.0) < 1e-12
        assert abs(st["centre"][0] - st["origin"][0] - 0.05) < 1e-12
        assert abs(st["sigma"] - st["nu"] * st["dt"] / st["h"] ** 2) < 1e-12


def test_gci_recovers_a_known_order():
    exact, c, p = 0.95, 0.4, 1.3
    hs = (1.0 / 16, 1.0 / 12, 1.0 / 8)
    vals = [exact + c * h ** p for h in hs]
    out = settling_sphere_ten_cate_3d.gci(vals, hs)
    assert abs(out["p"] - p) < 1e-9
    assert abs(out["extrapolated"] - exact) < 1e-12
    assert not out["oscillatory"]
    # GCI_fine bounds the fine-grid error with the safety factor 1.25
    assert abs(out["gci_fine"] - 1.25 * abs(vals[0] - exact) / vals[0]) < 1e-9
    osc = settling_sphere_ten_cate_3d.gci([1.0, 1.01, 0.995], hs)
    assert osc["oscillatory"]


def test_discrete_volume_of_the_sphere():
    """sum (1 - mu0) h^3 over the x-faces: V (1 + 0.392 (eps/R)^2) up to sampling, for the cosine kernel."""
    for d_cells in (8, 16):
        h = settling_sphere_ten_cate_3d.DIAMETER / d_cells
        n = int(d_cells) + 6
        grid = Grid((n, n, n), h)
        xc = tuple(0.5 * n * h + 0.1234 * h for _ in range(3))
        d, _ = settling_sphere_ten_cate_3d.sphere_sdf(tuple(jnp.asarray(p) for p in grid.faces(0)), xc)
        m = float(jnp.sum(1.0 - kern0(d / h))) * h ** 3
        predicted = 1.0 + 6.0 * (1.0 / 12.0 - 1.0 / (2.0 * math.pi ** 2)) * 2.0 * (h / settling_sphere_ten_cate_3d.RADIUS) ** 2
        assert abs(m / settling_sphere_ten_cate_3d.VOLUME - predicted) < 2e-3, (d_cells, m / settling_sphere_ten_cate_3d.VOLUME, predicted)


# --------------------------------------------------------------------------- the gravity option (2D, B14's box)

S, GX, VOL, DT = 2.0, 0.7, math.pi * cylinder_added_mass_2d.R ** 2, 0.01
FORCE = ((S - 1.0) * VOL * GX, 0.0, 0.0)     # the same weight minus buoyancy as a constant force


@functools.lru_cache(maxsize=None)
def _b14_run(gravity, force=(0.0, 0.0, 0.0), n=48, steps=3, density_ratio=S, offset=(0.0, 0.0)):
    """B14's cylinder in its concentric wall, from rest; cached, one compilation per variant."""
    grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
    body = RigidBody(cylinder_added_mass_2d.body_sdf, density_ratio, force)
    step = make_coupled_step(grid, cylinder_added_mass_2d.NU, DT, body, Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity),
                             gravity=gravity)
    zeros = jnp.zeros(grid.shape)
    xc = tuple(jnp.asarray(c + o) for c, o in zip(cylinder_added_mass_2d.CENTRE, offset))
    state = ((zeros, zeros), zeros, xc, jnp.zeros(3), jnp.zeros(3))

    def body_fn(c, _):
        c = step(c)
        return c, c[3]

    final, qs = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=steps))(state)
    return final, np.asarray(qs)


def test_gravity_with_a_given_volume_is_the_constant_force():
    _, with_gravity = _b14_run(Gravity((GX, 0.0), volume=VOL))
    _, with_force = _b14_run(None, FORCE)
    np.testing.assert_allclose(with_gravity, with_force, rtol=1e-12, atol=1e-15)


def test_first_step_acceleration_is_weight_over_mass_plus_added_mass():
    """At the impulsive start a = (s - 1) V g / (s V + m_a), m_a of a cylinder in a concentric wall."""
    _, qs = _b14_run(Gravity((GX, 0.0), volume=VOL))
    a = qs[0, 0] / DT
    exact = (S - 1.0) * VOL * GX / (S * VOL + cylinder_added_mass_2d.added_mass())
    assert abs(a - exact) < 0.1 * abs(exact), (a, exact)
    assert abs(qs[0, 1]) < 1e-12 * abs(qs[0, 0])


def test_neutrally_buoyant_cylinder_stays_at_rest():
    """s = 1 with gravity (discrete volume), off-centre, fluid at rest: no motion, the field stays zero."""
    final, qs = _b14_run(Gravity((0.3, -GX), volume=None), n=16, density_ratio=1.0, offset=(0.37, -0.21))
    assert np.all(qs == 0.0)
    assert all(np.all(np.asarray(c) == 0.0) for c in final[0])


def test_gravity_rejects_a_deforming_body():
    from fluidcraft.ref.free_body import DeformingBody
    grid = Grid((16, 16), 0.1)
    dbody = DeformingBody(lambda *a: None, 1.0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        make_coupled_step(grid, 1e-3, 0.01, dbody, None, gravity=Gravity((0.0, -1.0)))


# --------------------------------------------------------------------------- 3D (the GPU jobs run these)

# The 3D coupled step is a graph of about 60 000 operations (six rigid modes, their fixed-order
# reductions and the multigrid of the batched solve); XLA's CPU compiler needs more than five
# minutes for it on a CPU node, so these run in the GPU jobs.
gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="3D coupled step: XLA CPU compilation takes more than 5 min")


@gpu_only
def test_neutrally_buoyant_sphere_stays_at_rest():
    """s = 1 with gravity (discrete volume), off-centre in a closed box of 10 x 10 x 18 cells: no motion."""
    d_cells, n = 4.0, (16, 16, 24)
    h = settling_sphere_ten_cate_3d.DIAMETER / d_cells
    grid = Grid(n, h)
    origin = (3 * h, 3 * h, 3 * h)
    box = ((n[0] - 6) * h, (n[1] - 6) * h, (n[2] - 6) * h)
    walls = Walls(settling_sphere_ten_cate_3d.make_box_sdf(origin, box), settling_sphere_ten_cate_3d.at_rest)
    body = RigidBody(settling_sphere_ten_cate_3d.sphere_sdf, 1.0, (0.0,) * 6)
    nu = 1e-4
    step = make_coupled_step(grid, nu, 0.1 * h * h / nu, body, walls,
                             gravity=Gravity((0.0, 0.0, -settling_sphere_ten_cate_3d.G), volume=None))
    zeros = jnp.zeros(grid.shape)
    xc = tuple(jnp.asarray(o + 0.5 * b + f * h) for o, b, f in zip(origin, box, (1.3, -0.7, 2.1)))
    state = ((zeros, zeros, zeros), zeros, xc, jnp.zeros(6), jnp.zeros(6))

    def body_fn(c, _):
        c = step(c)
        return c, c[3]

    final, qs = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=3))(state)
    assert np.all(np.asarray(qs) == 0.0)
    assert all(np.all(np.asarray(c) == 0.0) for c in final[0])
    assert all(float(a) == float(b) for a, b in zip(final[2], xc))


@gpu_only
def test_b11_short_run_falls_and_repeats_bitwise():
    """E4 at D/h = 4 for three steps, twice: same bits; a downward, lateral-free start."""
    setup = settling_sphere_ten_cate_3d.configure("E4", 4)
    sim = settling_sphere_ten_cate_3d.simulate("E4", 4, t_max=3.0 * setup["dt"], repeat=True, chunk=4)
    assert sim["repeat"]["bitwise_equal"]
    hist = sim["history"]
    assert hist.shape[0] == 3
    assert np.all(hist[:, 5] < 0.0)
    assert np.max(np.abs(hist[:, 3:5])) < 1e-9 * np.max(np.abs(hist[:, 5]))
    # impulsive start: (s - 1) V g / (s V + m_a) with m_a about V / 2 (unbounded sphere); BDIM at
    # D/h = 4 and the box walls move it by a few tens of percent at most
    s = setup["density_ratio"]
    a = -hist[0, 5] / setup["dt"]
    estimate = (s - 1.0) * settling_sphere_ten_cate_3d.G / (s + 0.5)
    assert 0.6 * estimate < a < 1.2 * estimate, (a, estimate)


# --------------------------------------------------------------------------- the march, with a stand-in step

def _stand_in(chunk=16):
    """The E4 setup on D/h = 8 with a cheap stand-in for the coupled step: the sphere accelerates
    at 2 m/s^2 to 0.12 m/s; tiny field arrays. Exercises the runner, the stops, the repeat, the
    checkpoint and the analysis without compiling the 3D coupled step."""
    setup = settling_sphere_ten_cate_3d.configure("E4", 8)
    dt = setup["dt"]

    def step(st):
        u, phi, xc, q, _ = st
        vz = jnp.maximum(q[2] - 2.0 * dt, -0.12)
        q_new = q.at[2].set(vz)
        return u, phi, (xc[0], xc[1], xc[2] + dt * vz), q_new, q

    small = jnp.zeros((2, 2, 2))
    init = ((small, small, small), small, tuple(jnp.asarray(np.float64(v)) for v in setup["centre"]),
            jnp.zeros(6), jnp.zeros(6))
    setup.update(monitor=(0.0, 0.0, 0.0), tol=1e-10, volume="exact", chunk=chunk, maxiter=500)
    runner = settling_sphere_ten_cate_3d.make_runner(step, chunk, setup["z_floor"], lambda u, xc: jnp.asarray(0.0),
                             lambda u: (jnp.asarray(0.0),) * 3)
    return setup, init, runner


def test_march_stops_repeats_and_resumes_bitwise(tmp_path):
    built = _stand_in()
    setup = built[0]
    full = settling_sphere_ten_cate_3d.simulate("E4", 8, built=built, repeat=True)
    assert full["done"] and full["repeat"]["bitwise_equal"]
    events = {e["label"]: e for e in full["events"]}
    assert 0.5 - 0.12 * setup["dt"] / settling_sphere_ten_cate_3d.DIAMETER <= events["snapshot"]["gap_over_d"] <= 0.5
    assert events["final"]["gap_over_d"] * settling_sphere_ten_cate_3d.DIAMETER <= setup["h"]
    a = settling_sphere_ten_cate_3d.analyse(setup, full["history"])
    assert abs(a["u_max"] - 0.12) < 1e-12
    assert a["t_at_gap"]["0.5"] is not None and a["checkpoints"][2]["t_fluidcraft"] is not None
    json_text = __import__("json").dumps(settling_sphere_ten_cate_3d.report(full), default=float)
    assert "u_max_over_u_inf" in json_text
    # an interrupted run (one chunk, then the budget is spent) resumes to the same bits
    ck = tmp_path / "ck.npz"
    part = settling_sphere_ten_cate_3d.simulate("E4", 8, built=built, budget=0.0, checkpoint=ck)
    assert not part["done"] and ck.exists() and part["history"].shape[0] == setup["chunk"]
    rest = settling_sphere_ten_cate_3d.simulate("E4", 8, built=built, checkpoint=ck, repeat=True)
    assert rest["done"] and rest["resumed"] and rest["repeat"]["bitwise_equal"]
    assert rest["history"].tobytes() == full["history"].tobytes()
    assert rest["state_sha256"] == full["state_sha256"]
    assert [s["start"] for s in rest["segments"]] == [0, setup["chunk"]]
