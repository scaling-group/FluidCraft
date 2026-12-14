"""Track M: the moving-body device parts against the reference layer.

Each part is fed the reference's own inputs and compared with the reference
computation (``fluidcraft.ref.swimmer2d``, ``fluidcraft.ref.free_body``, ``fluidcraft.ref.bdim``)
in float64: relative difference max |a - b| / max |b| below 1e-12, and where
the device follows the reference's operation order exactly the results are
checked bit for bit. Sums use the tree of ``ops.fixed_sum`` over the window, so
they are compared bit for bit with the window path of ``fluidcraft.ref.swimmer_step2d``
and to 1e-12 with the whole-grid sums of ``fluidcraft.ref.free_body``.

Every reference runs under ``jax.jit`` with the grid spacing, eps and dt as
Python constants, as the reference step does: XLA then turns a division by a
constant into a multiplication by its reciprocal, and the device code does the
same (cuda/body2d/include/fluidcraft/body2d/point.cuh).

Skipped unless the extension ``_fluidcraft_body2d`` is built and a GPU is present.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import eel_uniform_2d
from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.cuda import body2d as fbody
from fluidcraft.ref import swimmer2d
from fluidcraft.ref import swimmer2d, ops
from fluidcraft.ref.bdim import Immersion, immersion, kern0, mix, with_body
from fluidcraft.ref.bdim import divergence_source
from fluidcraft.ref.free_body import momentum_free
from fluidcraft.ref.free_body import _dot, _matvec, _pin_weak_cells, rigid_modes
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells

pytestmark = pytest.mark.skipif(not fbody.available(),
                                reason=fbody.unavailable_reason() or "body kernels unavailable")

TOL = 1e-12


def _rel(a, b, mask=None):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    if b.size == 0:
        return 0.0
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / (scale if scale > 0.0 else 1.0)


def _same(a, b, mask=None):
    a, b = np.asarray(a), np.asarray(b)
    if mask is not None:
        a, b = a[mask], b[mask]
    return bool(np.array_equal(a, b))


def _window_mask(grid, start, window):
    """Stored cells of the window starting at ``start`` (periodic wrap)."""
    mask = np.zeros(grid.shape, dtype=bool)
    ix = (int(start[0]) + np.arange(window[0])) % grid.shape[0]
    iy = (int(start[1]) + np.arange(window[1])) % grid.shape[1]
    mask[np.ix_(ix, iy)] = True
    return mask


def _take(a, start, window):
    return np.asarray(swimmer2d.take(jnp.asarray(a), [int(s) for s in start], window))


# --------------------------------------------------------------------------- swimmer reference

def _eel(h, box=eel_uniform_2d.BOX):
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    return grid, eel_uniform_2d.eel(h, "type10")


LATERAL = fbody.LateralGait2D(inextensible=False)       # these tests are the x = s eel: b5.eel(h, "type10") and this gait


def _shape(geo, *args, **kwargs):
    return geo.shape_lateral(*args, gait=LATERAL, **kwargs)


def reference_shape(grid, sw, eps, weak_link, sigma_on, xc, alpha, t, q):
    """``shape()`` and ``immersed(shp, q)`` of ``fluidcraft.ref.free_body._make_deforming_step`` (no walls)."""
    measure = swimmer2d.make_measure(grid, sw, eps=eps)
    h, n = grid.h, 2
    vol = h ** n
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    period = tuple(length if p else None for length, p in zip(grid.lengths, grid.periodic))
    link_sweeps = 4 * int(math.ceil(eps / h)) + 2

    def run(xc, alpha, t, q):
        smp = measure(xc, alpha, t)
        dist, normal = tuple(smp.dist), tuple(smp.normal)
        fluid_c = kern0(smp.dist_c / eps)
        rigid = rigid_modes(faces, xc, period)
        modes = [tuple(1.0 * c for c in m) for m in rigid]
        mu0 = tuple(kern0(dd / eps) for dd in dist)
        if weak_link > 0.0:
            mu0 = _pin_weak_cells(mu0, fluid_c, weak_link, link_sweeps)
        weight = tuple(1.0 - m for m in mu0)
        udef = tuple(1.0 * v for v in smp.velocity)
        free, c, mass = momentum_free(udef, modes, weight, vol)
        p = jnp.stack([_dot(modes[j], tuple(w * cc for w, cc in zip(weight, udef)), vol) for j in range(3)])
        sigma = (divergence_source(udef, smp.dist_c, eps, h) if sigma_on
                 else jnp.zeros(grid.shape))
        bvel = tuple(sum(q[k] * modes[k][d] for k in range(3)) + free[d] for d in range(n))
        imm = immersion(dist, normal, bvel, eps, sigma)
        if weak_link > 0.0:
            mu1n = tuple(tuple(jnp.where(m == 0.0, 0.0, cc) for cc in row) for m, row in zip(mu0, imm.mu1n))
            imm = dataclasses.replace(imm, mu0=mu0, mu1n=mu1n)
        return {"smp": smp, "imm": imm, "fluid_c": fluid_c, "free": free, "c": c, "mass": mass, "p": p,
                "modes": modes, "rigid": rigid}

    return jax.jit(run)(tuple(jnp.asarray(x) for x in xc), jnp.asarray(alpha), jnp.asarray(t),
                        jnp.asarray(q))


def _placed(sw, xc, alpha, t):
    pl = jax.jit(lambda x, a, tt: swimmer2d.placed(sw, x, a, tt))(tuple(jnp.asarray(v) for v in xc),
                                                            jnp.asarray(alpha), jnp.asarray(t))
    return (pl.midline, pl.angle, pl.velocity, pl.rate, pl.outline)


POSES = {
    "middle": ((7.3, 1.93), 0.3, 0.7),
    "seam": ((0.12, 3.70), -0.4, 1.35),   # the window wraps in both directions
    "rest": ((8.24, 1.92), 0.0, 0.0),     # straight body at the start
}
Q = (0.31, -0.07, 0.42)


@pytest.fixture(scope="module")
def eel02():
    grid, sw = _eel(0.02)
    return grid, sw


@pytest.mark.parametrize("pose", list(POSES))
def test_kinematics_inextensible_matches_placed(pose):
    """The device gait with ``inextensible`` against ``b5.eel(h, "inextensible")`` (tangent angle asin(dy/ds))."""
    h = 0.02
    grid = Grid((int(round(eel_uniform_2d.BOX[0] / h)), int(round(eel_uniform_2d.BOX[1] / h))), h)
    sw = eel_uniform_2d.eel(h, "inextensible")
    xc, alpha, t = POSES[pose]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    got = geo.shape_lateral(xc, alpha, t, Q, gait=fbody.LateralGait2D(inextensible=True)).placed
    want = _placed(sw, xc, alpha, t)
    for g, w, name in zip(got, want, ("midline", "angle", "velocity", "rate", "outline")):
        g = np.asarray(g)[0]
        assert _rel(g, w) < TOL, (pose, name, _rel(g, w))


def test_default_gait_is_the_default_eel():
    """One default: the device gait made without arguments is the midline ``b5.eel(h)`` has."""
    assert fbody.LateralGait2D().inextensible == (eel_uniform_2d.DEFAULT_KINEMATICS == "inextensible")
    assert fbody.LateralGait2D(inextensible=False).inextensible is False


@pytest.mark.parametrize("pose", list(POSES))
def test_kinematics_type10_matches_placed(eel02, pose):
    grid, sw = eel02
    xc, alpha, t = POSES[pose]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    got = _shape(geo, xc, alpha, t, Q).placed
    want = _placed(sw, xc, alpha, t)
    for g, w, name in zip(got, want, ("midline", "angle", "velocity", "rate", "outline")):
        g = np.asarray(g)[0]
        assert _rel(g, w) < TOL, (pose, name, _rel(g, w))


@pytest.mark.parametrize("t", [0.4, 1.7])
def test_kinematics_curvature_matches_placed(t):
    """The B16 fish: theta and r integrated on the device with the reference's prefix-sum tree."""
    from fluidcraft.cases.bodies import fish_2d
    h = 0.02
    grid = Grid((int(round(eel_uniform_2d.BOX[0] / h)), int(round(eel_uniform_2d.BOX[1] / h))), h)
    sw = fish_2d.fish(h)
    xc, alpha = (6.1, 2.2), -0.25
    geo = fbody.SwimGeom2D(grid, sw, eps=h, weak_link=eel_uniform_2d.WEAK_LINK)
    gait = fbody.CurvatureGait2D(fish_2d.A_HEAD, fish_2d.A_TAIL, eel_uniform_2d.LENGTH, eel_uniform_2d.PERIOD, eel_uniform_2d.RAMP_PERIODS)
    shp = geo.shape_curvature(xc, alpha, t, Q, gait=gait)
    want = _placed(sw, xc, alpha, t)
    for g, w, name in zip(shp.placed, want, ("midline", "angle", "velocity", "rate", "outline")):
        g = np.asarray(g)[0]
        assert _rel(g, w) < TOL, (t, name, _rel(g, w))
    ref = reference_shape(grid, sw, h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    for d in range(2):
        assert _rel(shp.mu0[d][0], ref["imm"].mu0[d]) < TOL


def _check_derived(shp, mu0, mu1n):
    """The step solver's buffers as fluidcraft.cuda.step2d.Flow2D derives them (periodic grid: w = mu0)."""
    for d in range(2):
        band = np.asarray(mu0[d]) != 1.0
        for e in range(2):
            band = band | (np.asarray(mu1n[d][e]) != 0.0)
        assert _same(np.asarray(shp.band[d])[0], band.astype(np.uint8)), ("band", d)
        assert _same(shp.w[d][0], mu0[d]), ("w", d)
    dead = np.asarray(dead_cells(tuple(jnp.asarray(m) for m in mu0)))
    assert _same(np.asarray(shp.dead)[0], dead.astype(np.uint8)), "dead"
    assert _same(np.asarray(shp.live_c)[0], (~dead).astype(np.float64)), "live"


def _check_shape(grid, sw, geo, shp, ref, start, full: bool):
    eps, h = geo.eps, grid.h
    win = geo.window
    smp = ref["smp"]
    # window diagnostics against the whole-grid measure
    sets = (smp.dist[0], smp.dist[1], smp.dist_c)
    dref = [_take(x, start, win) for x in sets]
    near = [np.abs(d) < eps + h for d in dref]
    for k in range(3):
        mine = np.asarray(shp.dist[k])[0]
        mask = None if full else near[k]
        assert _same(mine, dref[k], mask), ("dist", k, _rel(mine, dref[k], mask))
    for d in range(2):
        for e in range(2):
            mine = np.asarray(shp.normal[d][e])[0]
            want = _take(smp.normal[d][e], start, win)
            mask = None if full else near[d]
            assert _same(mine, want, mask), ("normal", d, e, _rel(mine, want, mask))
        need = np.ones(win, bool) if full else (dref[d] < eps + h)
        mine = np.asarray(shp.udef_raw[d])[0]
        want = _take(smp.velocity[d], start, win)
        assert _rel(mine, want, need) < TOL and _same(mine, want, need), ("udef_raw", d, _rel(mine, want, need))
    # full-grid immersion data, everywhere
    imm = ref["imm"]
    for d in range(2):
        assert _same(shp.mu0[d][0], imm.mu0[d]), ("mu0", d, _rel(shp.mu0[d][0], imm.mu0[d]))
        for e in range(2):
            assert _same(shp.mu1n[d][e][0], imm.mu1n[d][e]), ("mu1n", d, e,
                                                             _rel(shp.mu1n[d][e][0], imm.mu1n[d][e]))
    assert _same(shp.fluid_c[0], ref["fluid_c"]), _rel(shp.fluid_c[0], ref["fluid_c"])
    assert _rel(shp.sigma[0], imm.sigma) < TOL, _rel(shp.sigma[0], imm.sigma)
    _check_derived(shp, imm.mu0, imm.mu1n)
    # sums: another fixed tree (window) than the whole-grid reference
    assert _rel(shp.mass[0], ref["mass"]) < TOL, (np.asarray(shp.mass[0]), np.asarray(ref["mass"]))
    pscale = float(np.max(np.abs(np.asarray(ref["mass"])))) * float(np.max(np.abs(np.asarray(smp.velocity[0]))))
    assert float(np.max(np.abs(np.asarray(shp.momentum[0]) - np.asarray(ref["p"])))) <= TOL * pscale
    cscale = max(float(np.max(np.abs(np.asarray(smp.velocity[0])))), 1e-300)
    assert float(np.max(np.abs(np.asarray(shp.correction[0]) - np.asarray(ref["c"])))) <= TOL * cscale
    # body velocity and momentum-free u_def where the step reads them (inside the window, d < eps + h)
    wmask = _window_mask(grid, start, win)
    for d in range(2):
        read = wmask & (np.asarray(smp.dist[d]) < eps + h)
        assert _rel(shp.udef[d][0], ref["free"][d], read) < TOL
        assert _rel(shp.body[d][0], imm.body[d], read) < TOL
    return near


@pytest.mark.parametrize("pose", list(POSES))
@pytest.mark.parametrize("full", [True, False])
def test_swimmer_shape_matches_reference(eel02, pose, full):
    grid, sw = eel02
    xc, alpha, t = POSES[pose]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK, full=full)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    ref = reference_shape(grid, sw, grid.h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    start = np.asarray(shp.start)[0]
    want_start = [int(np.floor(xc[e] / grid.h + grid.ghost[e] - 0.5 * geo.window[e])) for e in range(2)]
    assert list(start) == want_start
    _check_shape(grid, sw, geo, shp, ref, start, full)
    assert float(shp.extent[0]) < geo.window[0] * grid.h / 2


def test_band_mode_leaves_the_step_unchanged(eel02):
    """Band mode differs from the reference only where the step multiplies by an exact zero."""
    grid, sw = eel02
    xc, alpha, t = POSES["middle"]
    placed = _placed(sw, xc, alpha, t)
    full = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK, full=True).shape_placed(placed, xc, Q)
    band = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK, full=False).shape_placed(placed, xc, Q)
    for a, b in ((full.mu0, band.mu0), (full.mu1n[0], band.mu1n[0]), (full.mu1n[1], band.mu1n[1])):
        for x, y in zip(a, b):
            assert _same(x, y)
    for name in ("sigma", "fluid_c", "correction", "mass", "momentum"):
        assert _same(getattr(full, name), getattr(band, name)), name
    rng = np.random.default_rng(5)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))

    def mixed(s):
        im = Immersion(tuple(m[0] for m in s.mu0), tuple(tuple(c[0] for c in row) for row in s.mu1n),
                       tuple(b[0] for b in s.body), s.sigma[0])
        return jax.jit(lambda ff, ii: mix(ff, ii, grid.h))(f, im)

    for x, y in zip(mixed(full), mixed(band)):
        assert _same(x, y)


@pytest.mark.parametrize("pose", ["middle", "seam"])
def test_type10_chain_matches_reference(eel02, pose):
    """Device kinematics and band geometry against the reference from (x_c, alpha, t)."""
    grid, sw = eel02
    xc, alpha, t = POSES[pose]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = _shape(geo, xc, alpha, t, Q)
    ref = reference_shape(grid, sw, grid.h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    imm = ref["imm"]
    for d in range(2):
        assert _rel(shp.mu0[d][0], imm.mu0[d]) < TOL
        for e in range(2):
            assert _rel(shp.mu1n[d][e][0], imm.mu1n[d][e]) < TOL
    assert _rel(shp.sigma[0], imm.sigma) < TOL
    assert _rel(shp.fluid_c[0], ref["fluid_c"]) < TOL
    assert _rel(shp.mass[0], ref["mass"]) < TOL


def test_production_grid_matches_reference():
    """B5 at h = 0.005 L (2048 x 768), band mode, the case of the speed target."""
    grid, sw = _eel(0.005)
    xc, alpha, t = (8.07, 1.91), 0.12, 2.3
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    ref = reference_shape(grid, sw, grid.h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    _check_shape(grid, sw, geo, shp, ref, np.asarray(shp.start)[0], full=False)


def test_incremental_window_restores_the_far_values(eel02):
    grid, sw = eel02
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    xa, xb = (7.3, 1.93), (7.3 - 9.4 * grid.h, 1.93 + 5.2 * grid.h)
    a = _shape(geo, xa, 0.3, 0.7, Q)
    b_inc = _shape(geo, xb, 0.31, 0.71, Q, previous=a)
    b_new = _shape(geo, xb, 0.31, 0.71, Q)
    for name in ("mu0", "body", "udef"):
        for x, y in zip(getattr(b_inc, name), getattr(b_new, name)):
            assert _same(x, y), name
    for x, y in zip(b_inc.mu1n, b_new.mu1n):
        assert _same(x[0], y[0]) and _same(x[1], y[1])
    assert _same(b_inc.sigma, b_new.sigma) and _same(b_inc.fluid_c, b_new.fluid_c)
    for name in ("band", "w"):
        for x, y in zip(getattr(b_inc, name), getattr(b_new, name)):
            assert _same(x, y), name
    assert _same(b_inc.live_c, b_new.live_c) and _same(b_inc.dead, b_new.dead)


def test_body_velocity_of_stage_two(eel02):
    grid, sw = eel02
    xc, alpha, t = POSES["middle"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    q2 = (-0.12, 0.05, 0.9)
    shp = _shape(geo, xc, alpha, t, Q)
    b2 = geo.body_velocity(shp, xc, q2)
    direct = _shape(geo, xc, alpha, t, q2)
    wmask = _window_mask(grid, np.asarray(shp.start)[0], geo.window)
    for x, y in zip(b2, direct.body):
        assert _same(np.asarray(x)[0][wmask], np.asarray(y)[0][wmask])


def _digest(arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return m.hexdigest()


def test_swimmer_is_bitwise_deterministic(eel02):
    grid, sw = eel02
    xc, alpha, t = POSES["seam"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    runs = []
    for _ in range(3):
        s = _shape(geo, xc, alpha, t, Q)
        runs.append([*s.mu0, *s.mu1n[0], *s.mu1n[1], *s.body, s.sigma, s.fluid_c, s.correction, s.mass,
                     s.momentum])
    digests = {_digest(r) for r in runs}
    assert len(digests) == 1
    out = os.environ.get("FLUIDCRAFT_BODY_DIGESTS")
    if out:
        with open(out, "a") as f:
            f.write(json.dumps({"test": "swimmer_seam", "digest": digests.pop(),
                                "device": jax.devices()[0].device_kind}) + "\n")


# --------------------------------------------------------------------------- Schur parts (swimmer)

def _realistic(grid, imm, inputs):
    """The stage inputs with mixed = mix(f, imm) and f_ref = f, so that mixed - f_ref vanishes
    outside the bands as in the step (random fields would differ everywhere)."""
    f = inputs["fref"]
    mixed = jax.jit(lambda ff, ii: mix(ff, ii, grid.h))(f, imm)
    out = dict(inputs)
    out["mixed"] = tuple(mixed)
    return out


def _stage_inputs(grid, seed):
    rng = np.random.default_rng(seed)

    def smooth(scale):
        x = rng.standard_normal(grid.shape)
        for _ in range(3):
            x = 0.25 * (np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1))
        return jnp.asarray(scale * x)

    return {"mixed": (smooth(1.0), smooth(1.0)), "fref": (smooth(1.0), smooth(1.0)),
            "phis": [smooth(0.1) for _ in range(4)], "u": (smooth(1.0), smooth(1.0)),
            "vec": [jnp.asarray(rng.standard_normal(3)) for _ in range(4)],
            "mass_n": jnp.asarray(np.diag([1.0, 1.1, 0.2]) + 0.01 * rng.standard_normal((3, 3)))}


def _influence_ref(grid, imm, e, coef, live=None):
    """``coef * mix(0, b = e)`` and its divergence (masked by ``live``), jitted as in the step."""
    def run(imm, e):
        zero = tuple(jnp.zeros(grid.shape) for _ in range(2))
        w = tuple(coef * c for c in mix(zero, with_body(imm, e), grid.h))
        div = ops.divergence(w, grid.h)
        return w, (div if live is None else jnp.where(live, div, 0.0))

    return jax.jit(run)(imm, e)


def _reference_stage(grid, imm, modes, rigid, own_c, inputs, ws, s, dt, coef, force, deforming, mass,
                     summer_window=None):
    """Impulses, d_imp and the Schur solve of the reference stage (whole grid or window sums), jitted."""
    def run(imm, modes, rigid, own_c, inputs, ws, mass):
        return _reference_stage_body(grid, imm, modes, rigid, own_c, inputs, ws, s, dt, coef, force,
                                     deforming, mass, summer_window)

    return jax.jit(run)(imm, modes, rigid, own_c, inputs, ws, mass)


def _reference_stage_body(grid, imm, modes, rigid, own_c, inputs, ws, s, dt, coef, force, deforming, mass,
                          summer_window):
    h, vol = grid.h, grid.h ** 2
    mixed, fref, phis = inputs["mixed"], inputs["fref"], inputs["phis"]
    if summer_window is None:
        def total(x):
            return ops.fixed_sum(x)
    else:
        start, win = summer_window

        def total(x):
            return ops.fixed_sum(swimmer2d.take(x, start, win))

    def dot(a, b):
        return vol * sum(total(x * y) for x, y in zip(a, b))

    def impulse(mx, f, phi):
        mix_part = jnp.stack([dot(e, tuple(a - b for a, b in zip(mx, f))) for e in modes])
        pres = jnp.stack([vol * total(own_c * phi * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h))
                          for e in rigid])
        return mix_part + pres

    imp = impulse(mixed, fref, phis[0])
    d_imp = jnp.stack([impulse(tuple(a + b for a, b in zip(fref, w)), fref, pk)
                       for w, pk in zip(ws, phis[1:])], axis=1)
    q_base, v_star, q_n, q_half = inputs["vec"]
    q_end = q_base + coef * v_star
    if deforming:
        residual = ((s - 1.0) * (_matvec(mass, q_end) - _matvec(inputs["mass_n"], q_n)) / dt
                    + (q_half + imp) / dt - jnp.asarray(force))
    else:
        residual = (s - 1.0) * mass @ (q_end - q_n) / dt + (q_half + imp) / dt - jnp.asarray(force)
    jac = coef * (s - 1.0) * mass / dt + d_imp / dt
    dv = jnp.linalg.solve(jac, -residual)
    return imp, d_imp, dv, v_star + dv, imp + _matvec(d_imp, dv)


@pytest.mark.parametrize("coef", [1.0, 0.5])
def test_swimmer_influence_matches_reference(eel02, coef):
    grid, sw = eel02
    xc, alpha, t = POSES["seam"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    ref = reference_shape(grid, sw, grid.h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    imm = ref["imm"]
    live = jnp.logical_not(dead_cells(imm.mu0))
    ws, rhs = fbody.influence(geo, shp, xc, coef)
    for k, e in enumerate(ref["modes"]):
        want, want_rhs = _influence_ref(grid, imm, e, coef, live)
        for d in range(2):
            assert _same(ws[k][d][0], want[d]), ("ws", k, d, _rel(ws[k][d][0], want[d]))
        assert _same(rhs[k][0], want_rhs), ("rhs", k, _rel(rhs[k][0], want_rhs))


def _window_sums_ref(grid, imm, modes, rigid, own_c, inputs, ws, start, win):
    """The 28 window sums (field x 7, before the volume factor) the device folds."""
    h = grid.h

    def total(x):
        return ops.fixed_sum(swimmer2d.take(x, start, win))

    mixed, fref, phis = inputs["mixed"], inputs["fref"], inputs["phis"]
    rows = []
    for fi in range(4):
        if fi == 0:
            delta = tuple(a - b for a, b in zip(mixed, fref))
        else:
            delta = tuple((a + b) - a for a, b in zip(fref, ws[fi - 1]))
        phi = phis[fi]
        row = [total(modes[0][0] * delta[0]), total(modes[1][1] * delta[1]),
               total(modes[2][0] * delta[0]), total(modes[2][1] * delta[1])]
        for e in rigid:
            row.append(total(own_c * phi * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, e)), h)))
        rows.append(jnp.stack(row))
    return jnp.stack(rows)


def test_impulse_window_sums_diagnostic(eel02):
    """Every one of the 28 window sums against the window-fold reference, eager and jitted."""
    grid, sw = eel02
    xc, alpha, t = POSES["middle"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    ref = reference_shape(grid, sw, grid.h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    inputs = _stage_inputs(grid, 11)
    ws, _ = fbody.influence(geo, shp, xc, 1.0)
    ws_j = [tuple(c[0] for c in w) for w in ws]
    start = [int(v) for v in np.asarray(shp.start)[0]]
    one = jnp.ones(grid.shape)
    _, sums = fbody.impulse(geo, shp, xc, tuple(m[None] for m in inputs["mixed"]),
                            tuple(m[None] for m in inputs["fref"]), ws, [p[None] for p in inputs["phis"]],
                            ref["mass"][None], inputs["mass_n"][None], *[v[None] for v in inputs["vec"]],
                            s=1.0, dt=0.01, coef=1.0, deforming=True, return_sums=True)
    mine = np.asarray(sums)[0]
    eager = np.asarray(_window_sums_ref(grid, ref["imm"], ref["modes"], ref["rigid"], one, inputs, ws_j,
                                        start, geo.window))
    jitted = np.asarray(jax.jit(lambda *a: _window_sums_ref(grid, *a, start, geo.window))(
        ref["imm"], ref["modes"], ref["rigid"], one, inputs, ws_j))
    np.set_printoptions(precision=17, linewidth=200)
    # eager divides by h, jit multiplies by 1 / h: the two references differ in the last bits
    assert _rel(eager, jitted) < TOL, ("eager vs jit", eager - jitted)
    assert _same(mine, jitted), ("device - reference", mine - jitted, "reference", jitted)


def test_impulse_is_bitwise_deterministic(eel02):
    """The 28 window sums and the Schur solve, repeated: the same bits every time."""
    grid, sw = eel02
    xc, alpha, t = POSES["seam"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    inputs = _stage_inputs(grid, 5)
    ws, _ = fbody.influence(geo, shp, xc, 0.5)
    runs = []
    for _ in range(5):
        out, sums = fbody.impulse(geo, shp, xc, tuple(m[None] for m in inputs["mixed"]),
                                  tuple(m[None] for m in inputs["fref"]), ws,
                                  [p[None] for p in inputs["phis"]], shp.mass, inputs["mass_n"][None],
                                  *[v[None] for v in inputs["vec"]], s=1.0, dt=0.01, coef=0.5,
                                  deforming=True, return_sums=True)
        runs.append(_digest([sums, *out]))
    assert len(set(runs)) == 1, runs
    path = os.environ.get("FLUIDCRAFT_BODY_DIGESTS")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"test": "impulse_seam", "digest": runs[0],
                                "device": jax.devices()[0].device_kind}) + "\n")


@pytest.mark.parametrize("coef", [1.0, 0.5])
def test_swimmer_impulse_and_schur_match_reference(eel02, coef):
    grid, sw = eel02
    xc, alpha, t = POSES["middle"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    ref = reference_shape(grid, sw, grid.h, eel_uniform_2d.WEAK_LINK, True, xc, alpha, t, Q)
    inputs = _stage_inputs(grid, 11)
    ws, _ = fbody.influence(geo, shp, xc, coef)
    ws_ref = [tuple(np.asarray(c)[0] for c in w) for w in ws]
    out = fbody.impulse(geo, shp, xc, tuple(m[None] for m in inputs["mixed"]),
                        tuple(m[None] for m in inputs["fref"]), ws, [p[None] for p in inputs["phis"]],
                        ref["mass"][None], inputs["mass_n"][None], *[v[None] for v in inputs["vec"]],
                        s=1.0, dt=0.01, coef=coef, deforming=True)
    ws_j = [tuple(jnp.asarray(c) for c in w) for w in ws_ref]
    start = [int(v) for v in np.asarray(shp.start)[0]]
    one = jnp.ones(grid.shape)
    # the same fixed tree over the window: the same bits for the impulses
    imp_w, d_imp_w, *_ = _reference_stage(grid, ref["imm"], ref["modes"], ref["rigid"], one, inputs, ws_j,
                                          1.0, 0.01, coef, (0.0, 0.0, 0.0), True, ref["mass"],
                                          summer_window=(start, geo.window))
    np.set_printoptions(precision=17)
    assert _same(out.imp[0], imp_w), (np.asarray(out.imp[0]) - np.asarray(imp_w), np.asarray(imp_w))
    assert _same(out.d_imp[0], d_imp_w), (np.asarray(out.d_imp[0]) - np.asarray(d_imp_w), np.asarray(d_imp_w))
    # the whole-grid reference with the step's inputs (mixed - f_ref zero outside the bands):
    # another tree, the solve by jnp.linalg.solve
    real = _realistic(grid, ref["imm"], inputs)
    out = fbody.impulse(geo, shp, xc, tuple(m[None] for m in real["mixed"]),
                        tuple(m[None] for m in real["fref"]), ws, [p[None] for p in real["phis"]],
                        ref["mass"][None], real["mass_n"][None], *[v[None] for v in real["vec"]],
                        s=1.0, dt=0.01, coef=coef, deforming=True)
    imp, d_imp, dv, v_new, imp_new = _reference_stage(grid, ref["imm"], ref["modes"], ref["rigid"], one,
                                                      real, ws_j, 1.0, 0.01, coef, (0.0, 0.0, 0.0),
                                                      True, ref["mass"])
    for got, want in ((out.imp[0], imp), (out.d_imp[0], d_imp), (out.dv[0], dv), (out.v_new[0], v_new),
                      (out.imp_new[0], imp_new)):
        assert _rel(got, want) < TOL, (np.asarray(got), np.asarray(want))


def test_field_update_matches_reference(eel02):
    grid, sw = eel02
    xc, alpha, t = POSES["seam"]
    geo = fbody.SwimGeom2D(grid, sw, eps=grid.h, weak_link=eel_uniform_2d.WEAK_LINK)
    shp = geo.shape_placed(_placed(sw, xc, alpha, t), xc, Q)
    inputs = _stage_inputs(grid, 3)
    ws, _ = fbody.influence(geo, shp, xc, 0.5)
    dv = jnp.asarray([0.013, -0.021, 0.007])
    u, phi = fbody.field_update(geo, shp, xc, tuple(c[None] for c in inputs["u"]), inputs["phis"][0][None],
                                ws, [p[None] for p in inputs["phis"][1:]], dv[None])
    mu = tuple(m[0] for m in shp.mu0)
    wsr = [tuple(c[0] for c in w) for w in ws]

    @jax.jit
    def ref(u, phis, wsr, mu, dv):
        grads = [ops.gradient(pk, grid.h) for pk in phis[1:]]
        want_u = tuple(ud + sum(dv[k] * (wsr[k][d] - mu[d] * gk[d]) for k, gk in enumerate(grads))
                       for d, ud in enumerate(u))
        want_phi = phis[0] + sum(dv[k] * pk for k, pk in enumerate(phis[1:]))
        return want_u, want_phi

    want_u, want_phi = ref(inputs["u"], inputs["phis"], wsr, mu, dv)
    for x, y in zip(u, want_u):
        assert _same(x[0], y), _rel(x[0], y)
    assert _same(phi[0], want_phi), _rel(phi[0], want_phi)


# --------------------------------------------------------------------------- rigid circle (B14)

def _b14(n=64):
    grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(2)]
    centres = tuple(jnp.asarray(p) for p in grid.centres())
    wd, wn, wb = [], [], []
    for d in range(2):
        dist, normal = cylinder_added_mass_2d.wall_sdf(faces[d])
        wd.append(jnp.asarray(dist))
        wn.append(tuple(jnp.asarray(c) for c in normal))
        wb.append(jnp.asarray(cylinder_added_mass_2d.wall_velocity(faces[d])[d]))
    wdc = jnp.asarray(cylinder_added_mass_2d.wall_sdf(centres)[0])
    return grid, faces, centres, (tuple(wd), tuple(wn), tuple(wb), wdc)


def reference_rigid(grid, faces, centres, walls, xc, q, eps):
    """``geometry(xc, q)`` and the mass matrix of the rigid path of make_coupled_step."""
    wall_d, wall_n, wall_b, wall_dc = walls
    h, vol = grid.h, grid.h ** 2

    def run(xc, q):
        dist, normal, own = [], [], []
        for d in range(2):
            db, nb = cylinder_added_mass_2d.body_sdf(faces[d], xc)
            o = db < wall_d[d]
            dist.append(jnp.where(o, db, wall_d[d]))
            normal.append(tuple(jnp.where(o, a, b) for a, b in zip(nb, wall_n[d])))
            own.append(o.astype(jnp.float64))
        own_c = (cylinder_added_mass_2d.body_sdf(centres, xc)[0] < wall_dc).astype(jnp.float64)
        rigid = rigid_modes(faces, xc)
        modes = [tuple(o * c for o, c in zip(own, m)) for m in rigid]
        bvel = tuple(own[d] * sum(q[k] * modes[k][d] for k in range(3)) + (1.0 - own[d]) * wall_b[d]
                     for d in range(2))
        imm = immersion(dist, normal, bvel, eps, jnp.zeros(grid.shape))
        mass = jnp.stack([jnp.stack([_dot(modes[j], tuple((1.0 - m) * c for m, c in zip(imm.mu0, modes[k])), vol)
                                     for k in range(3)]) for j in range(3)])
        return {"imm": imm, "own": own, "own_c": own_c, "modes": modes, "rigid": rigid, "mass": mass}

    return jax.jit(run)(tuple(jnp.asarray(x) for x in xc), jnp.asarray(q))


RIGID_POSES = {"centre": (2.5, 2.5), "off": (2.61, 2.37)}


@pytest.mark.parametrize("pose", list(RIGID_POSES))
def test_rigid_shape_matches_reference(pose):
    grid, faces, centres, walls = _b14()
    xc = RIGID_POSES[pose]
    circle = fbody.CircleGeom2D(grid, cylinder_added_mass_2d.R, grid.h, walls=walls)
    shp = circle.shape(xc, Q)
    ref = reference_rigid(grid, faces, centres, walls, xc, Q, grid.h)
    imm = ref["imm"]
    for d in range(2):
        assert _same(shp.mu0[d][0], imm.mu0[d]), ("mu0", d, _rel(shp.mu0[d][0], imm.mu0[d]))
        for e in range(2):
            assert _same(shp.mu1n[d][e][0], imm.mu1n[d][e]), ("mu1n", d, e)
        # the body velocity where the walls own the face or inside the window
        read = (np.asarray(ref["own"][d]) == 0.0) | _window_mask(grid, np.asarray(shp.start)[0], circle.window)
        assert _same(np.asarray(shp.body[d][0])[read], np.asarray(imm.body[d])[read]), ("body", d)
    assert _rel(shp.mass[0], ref["mass"]) < TOL, (np.asarray(shp.mass[0]), np.asarray(ref["mass"]))
    _check_derived(shp, imm.mu0, imm.mu1n)


def test_rigid_schur_parts_match_reference():
    grid, faces, centres, walls = _b14()
    xc = RIGID_POSES["off"]
    circle = fbody.CircleGeom2D(grid, cylinder_added_mass_2d.R, grid.h, walls=walls)
    shp = circle.shape(xc, Q)
    ref = reference_rigid(grid, faces, centres, walls, xc, Q, grid.h)
    imm = ref["imm"]
    ws, rhs = fbody.influence(circle, shp, xc, 0.5)
    ws_ref = []
    for k, e in enumerate(ref["modes"]):
        want, want_rhs = _influence_ref(grid, imm, e, 0.5)
        ws_ref.append(want)
        for d in range(2):
            assert _same(ws[k][d][0], want[d]), ("ws", k, d, _rel(ws[k][d][0], want[d]))
        assert _same(rhs[k][0], want_rhs), ("rhs", k, _rel(rhs[k][0], want_rhs))
    inputs = _realistic(grid, imm, _stage_inputs(grid, 7))
    s, dt, force = 0.5, 0.01, (1.0, 0.0, 0.0)
    out = fbody.impulse(circle, shp, xc, tuple(m[None] for m in inputs["mixed"]),
                        tuple(m[None] for m in inputs["fref"]), ws, [p[None] for p in inputs["phis"]],
                        ref["mass"][None], inputs["mass_n"][None], *[v[None] for v in inputs["vec"]],
                        s=s, dt=dt, coef=0.5, force=force, deforming=False)
    want = _reference_stage(grid, imm, ref["modes"], ref["rigid"], ref["own_c"], inputs, ws_ref, s, dt, 0.5,
                            force, False, ref["mass"])
    for got, w in zip((out.imp[0], out.d_imp[0], out.dv[0], out.v_new[0], out.imp_new[0]), want):
        assert _rel(got, w) < TOL, (np.asarray(got), np.asarray(w))


def test_rigid_incremental_window():
    grid, faces, centres, walls = _b14()
    circle = fbody.CircleGeom2D(grid, cylinder_added_mass_2d.R, grid.h, walls=walls)
    a = circle.shape((2.5, 2.5), Q)
    b_inc = circle.shape((2.5 + 4.3 * grid.h, 2.5 - 3.1 * grid.h), Q, previous=a)
    b_new = circle.shape((2.5 + 4.3 * grid.h, 2.5 - 3.1 * grid.h), Q)
    for x, y in zip((*b_inc.mu0, *b_inc.mu1n[0], *b_inc.mu1n[1], *b_inc.body, *b_inc.band, *b_inc.w,
                     b_inc.live_c, b_inc.dead),
                    (*b_new.mu0, *b_new.mu1n[0], *b_new.mu1n[1], *b_new.body, *b_new.band, *b_new.w,
                     b_new.live_c, b_new.dead)):
        assert _same(x, y)
