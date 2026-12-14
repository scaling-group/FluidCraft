"""Verification triad of the CUDA kernels against the reference layer.

For every kernel: the forward result against the reference pointwise, the
adjoint by the dot-product test, JVP and VJP against JAX autodiff of the
reference plus a finite-difference spot check, bitwise determinism, and
bitwise equality of a vmapped batch with the environments run one by one.

Skipped unless the extension ``_fluidcraft_kernels`` is built and a GPU is present.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cuda import kernels
from fluidcraft.ref import bdim
from fluidcraft.ref.grid import Grid

pytestmark = pytest.mark.skipif(not kernels.available(),
                                reason=kernels.unavailable_reason() or "CUDA kernels unavailable")

# Forward against the reference: norm-wise relative error (max |a - b| / max |b|).
FORWARD_TOL = {jnp.float64: 1e-12, jnp.float32: 1e-6}
ADJOINT_TOL = 1e-12  # dot-product test, float64

GRIDS = {2: (24, 20), 3: (12, 10, 8)}  # unequal sizes catch swapped axes


def _grid(ndim):
    return Grid(GRIDS[ndim], 2.0 * np.pi / GRIDS[ndim][0])


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / (scale if scale > 0.0 else 1.0))


def _tree_rel(a, b):
    errs = jax.tree.leaves(jax.tree.map(_rel, a, b))
    return max(errs) if errs else 0.0


def _fields(grid, rng, dtype, count=None):
    count = grid.ndim if count is None else count
    return tuple(jnp.asarray(rng.standard_normal(grid.shape), dtype) for _ in range(count))


def _dot(a, b):
    return sum(float(jnp.vdot(x, y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def _ball(grid):
    centre = tuple(0.5 * n * grid.h + 0.1 for n in grid.shape)
    radius = 0.3 * min(grid.shape) * grid.h

    def sdf(points):
        rel = [p - c for p, c in zip(points, centre)]
        r = jnp.sqrt(sum(x * x for x in rel))
        safe = jnp.where(r > 0.0, r, 1.0)
        return r - radius, tuple(x / safe for x in rel)

    def velocity(points):
        return tuple(jnp.sin(points[(d + 1) % len(points)]) for d in range(len(points)))

    return sdf, velocity


def _immersion(grid, rng, dtype, kind):
    """BDIM data of a ball ("measured"), or random weights in every cell ("random")."""
    n = grid.ndim
    if kind == "measured":
        imm = bdim.measure(grid, *_ball(grid))
        return jax.tree.map(lambda a: jnp.asarray(a, dtype), imm)
    mu0 = tuple(jnp.asarray(rng.uniform(0.0, 1.0, grid.shape), dtype) for _ in range(n))
    mu1n = tuple(tuple(jnp.asarray(0.3 * grid.h * rng.standard_normal(grid.shape), dtype)
                       for _ in range(n)) for _ in range(n))
    body = _fields(grid, rng, dtype)
    return bdim.Immersion(mu0, mu1n, body, jnp.zeros(grid.shape, dtype))


# ---- kernel C: BDIM mixing --------------------------------------------------

@pytest.fixture(scope="module")
def kbdim():
    from fluidcraft.cuda.kernels import bdim as module
    return module


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("kind", ["measured", "random"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_mix_forward_matches_reference(kbdim, ndim, kind, dtype):
    grid = _grid(ndim)
    rng = np.random.default_rng(10 + ndim)
    imm = _immersion(grid, rng, dtype, kind)
    f = _fields(grid, rng, dtype)
    got = jax.jit(lambda f, imm: kbdim.mix(f, imm, grid.h))(f, imm)
    want = bdim.mix(f, imm, grid.h)
    assert all(g.dtype == dtype and g.shape == grid.shape for g in got)
    err = _tree_rel(got, want)
    assert err <= FORWARD_TOL[dtype], err


@pytest.mark.parametrize("ndim", [2, 3])
def test_mix_adjoint_dot_product(kbdim, ndim):
    grid = _grid(ndim)
    rng = np.random.default_rng(20 + ndim)
    imm = _immersion(grid, rng, jnp.float64, "random")
    vf, vb, w = (_fields(grid, rng, jnp.float64) for _ in range(3))
    av = kbdim.mix(vf, bdim.Immersion(imm.mu0, imm.mu1n, vb, imm.sigma), grid.h)
    ct_f, ct_b = kbdim.mix_adjoint(w, imm, grid.h)
    lhs = _dot(av, w)
    rhs = _dot(vf, ct_f) + _dot(vb, ct_b)
    assert abs(lhs - rhs) <= ADJOINT_TOL * abs(lhs), (lhs, rhs)


@pytest.mark.parametrize("ndim", [2, 3])
def test_mix_jvp_matches_reference(kbdim, ndim):
    grid = _grid(ndim)
    rng = np.random.default_rng(30 + ndim)
    imm = _immersion(grid, rng, jnp.float64, "measured")
    f = _fields(grid, rng, jnp.float64)
    tf = _fields(grid, rng, jnp.float64)
    timm = _immersion(grid, rng, jnp.float64, "random")  # tangents of body, mu0 and mu1n
    # the measured primal also carries dist and normal, which the mixing does not read
    timm = bdim.Immersion(timm.mu0, timm.mu1n, timm.body, timm.sigma,
                          jax.tree.map(jnp.zeros_like, imm.dist),
                          jax.tree.map(jnp.zeros_like, imm.normal))
    for tangents in [(tf, jax.tree.map(jnp.zeros_like, timm)), (tf, timm)]:
        got = jax.jvp(lambda f, imm: kbdim.mix(f, imm, grid.h), (f, imm), tangents)
        want = jax.jvp(lambda f, imm: bdim.mix(f, imm, grid.h), (f, imm), tangents)
        assert _tree_rel(got, want) <= 1e-12


@pytest.mark.parametrize("ndim", [2, 3])
def test_mix_vjp_matches_reference(kbdim, ndim):
    grid = _grid(ndim)
    rng = np.random.default_rng(40 + ndim)
    imm = _immersion(grid, rng, jnp.float64, "measured")
    f = _fields(grid, rng, jnp.float64)
    w = _fields(grid, rng, jnp.float64)
    _, vjp_k = jax.vjp(lambda f, imm: kbdim.mix(f, imm, grid.h), f, imm)
    _, vjp_r = jax.vjp(lambda f, imm: bdim.mix(f, imm, grid.h), f, imm)
    got, want = vjp_k(w), vjp_r(w)
    assert _tree_rel(got, want) <= 1e-12


def test_mix_gradient_finite_difference(kbdim):
    grid = _grid(2)
    rng = np.random.default_rng(50)
    imm = _immersion(grid, rng, jnp.float64, "measured")
    f, w, v = (_fields(grid, rng, jnp.float64) for _ in range(3))
    vimm = _immersion(grid, rng, jnp.float64, "random")

    def loss(f, imm):
        u = kbdim.mix(f, imm, grid.h)
        return sum(jnp.sum(jnp.sin(ud) * wd) for ud, wd in zip(u, w))

    gf, gimm = jax.grad(loss, argnums=(0, 1))(f, imm)
    directional = _dot(gf, v) + _dot((gimm.body, gimm.mu0, gimm.mu1n),
                                     (vimm.body, vimm.mu0, vimm.mu1n))

    def shifted(s):
        move = lambda a, b: jax.tree.map(lambda x, y: x + s * y, a, b)
        return move(f, v), bdim.Immersion(move(imm.mu0, vimm.mu0), move(imm.mu1n, vimm.mu1n),
                                          move(imm.body, vimm.body), imm.sigma)

    eps = 1e-6
    fd = (float(loss(*shifted(eps))) - float(loss(*shifted(-eps)))) / (2.0 * eps)
    assert abs(fd - directional) <= 1e-6 * abs(directional), (fd, directional)


def test_mix_is_bitwise_deterministic(kbdim):
    grid = _grid(2)
    rng = np.random.default_rng(60)
    imm = _immersion(grid, rng, jnp.float64, "measured")
    f, w = (_fields(grid, rng, jnp.float64) for _ in range(2))
    run = jax.jit(lambda f, w, imm: (kbdim.mix(f, imm, grid.h), kbdim.mix_adjoint(w, imm, grid.h)))
    first = jax.tree.map(np.asarray, run(f, w, imm))
    for _ in range(3):
        again = jax.tree.map(np.asarray, run(f, w, imm))
        jax.tree.map(np.testing.assert_array_equal, first, again)


@pytest.mark.parametrize("shared_geometry", [False, True])
def test_mix_vmap_equals_single_runs_bitwise(kbdim, shared_geometry):
    grid = _grid(2)
    rng = np.random.default_rng(70)
    envs = 5
    imms = [_immersion(grid, rng, jnp.float32, "random") for _ in range(envs)]
    fs = [_fields(grid, rng, jnp.float32) for _ in range(envs)]
    if shared_geometry:
        imms = [bdim.Immersion(imms[0].mu0, imms[0].mu1n, imm.body, imm.sigma) for imm in imms]
    stack = lambda xs: jax.tree.map(lambda *a: jnp.stack(a), *xs)
    imm_axes = (bdim.Immersion(None, None, 0, 0) if shared_geometry else 0)
    batch_imm = stack(imms)
    if shared_geometry:
        batch_imm = bdim.Immersion(imms[0].mu0, imms[0].mu1n, batch_imm.body, batch_imm.sigma)
    run = jax.jit(jax.vmap(lambda f, imm: kbdim.mix(f, imm, grid.h), in_axes=(0, imm_axes)))
    batched = run(stack(fs), batch_imm)
    single = jax.jit(lambda f, imm: kbdim.mix(f, imm, grid.h))
    for k in range(envs):
        one = single(fs[k], imms[k])
        for d in range(2):
            np.testing.assert_array_equal(np.asarray(batched[d][k]), np.asarray(one[d]))


def test_mix_grad_under_vmap(kbdim):
    """vmap of grad and grad of a vmapped sum agree with the reference."""
    grid = _grid(2)
    rng = np.random.default_rng(80)
    envs = 3
    imm = _immersion(grid, rng, jnp.float64, "measured")
    f = tuple(jnp.asarray(rng.standard_normal((envs,) + grid.shape)) for _ in range(2))
    w = tuple(jnp.asarray(rng.standard_normal((envs,) + grid.shape)) for _ in range(2))

    def loss(mix_fn, f, w, imm):
        return sum(jnp.sum(jnp.sin(u) * c) for u, c in zip(mix_fn(f, imm, grid.h), w))

    def per_env(mix_fn):
        grad = jax.grad(lambda f, w, imm: loss(mix_fn, f, w, imm), argnums=(0, 2))
        return jax.vmap(grad, in_axes=(0, 0, None))(f, w, imm)

    def total(mix_fn):
        batch = lambda f, imm: jnp.sum(jax.vmap(lambda a, b: loss(mix_fn, a, b, imm))(f, w))
        return jax.grad(batch, argnums=(0, 1))(f, imm)

    assert _tree_rel(per_env(kbdim.mix), per_env(bdim.mix)) <= 1e-12
    # the shared immersion is broadcast by the kernel; its cotangent sums the environments
    assert _tree_rel(total(kbdim.mix), total(bdim.mix)) <= 1e-12


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("ndim", [2, 3])
def test_mix_movers_agree_bitwise(kbdim, ndim, dtype):
    """The scalar and the pack data movement give the same bits."""
    grid = _grid(ndim)
    rng = np.random.default_rng(90 + ndim)
    imm = _immersion(grid, rng, dtype, "random")
    f, w = (_fields(grid, rng, dtype) for _ in range(2))
    for fn in (lambda m: kbdim.mix(f, imm, grid.h, mover=m),
               lambda m: kbdim.mix_adjoint(w, imm, grid.h, mover=m)):
        scalar, pack = (jax.tree.map(np.asarray, jax.jit(lambda: fn(m))()) for m in ("scalar", "pack"))
        jax.tree.map(np.testing.assert_array_equal, scalar, pack)


# ---- kernel A: advection-diffusion predictor --------------------------------

NU, DT = 0.05, 0.02


@pytest.fixture(scope="module")
def kadv():
    from fluidcraft.cuda.kernels import advect as module
    return module


def _predictor(kadv, grid, mover="auto"):
    return lambda u: kadv.predictor(u, grid.h, NU, DT, mover=mover)


def _reference_predictor(kadv, grid):
    return lambda u: kadv.reference_predictor(u, grid.h, NU, DT)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_forward_matches_reference(kadv, ndim, dtype):
    grid = _grid(ndim)
    rng = np.random.default_rng(100 + ndim)
    u = _fields(grid, rng, dtype)
    got = jax.jit(_predictor(kadv, grid))(u)
    want = _reference_predictor(kadv, grid)(u)
    assert all(g.dtype == dtype and g.shape == grid.shape for g in got)
    err = _tree_rel(got, want)
    assert err <= FORWARD_TOL[dtype], err


@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_tangent_matches_jvp_of_reference(kadv, ndim):
    grid = _grid(ndim)
    rng = np.random.default_rng(110 + ndim)
    u, v = (_fields(grid, rng, jnp.float64) for _ in range(2))
    want_p, want_t = jax.jvp(_reference_predictor(kadv, grid), (u,), (v,))
    tangent = kadv.predictor_tangent(u, v, grid.h, NU, DT)
    assert _tree_rel(tangent, want_t) <= 1e-12
    got_p, got_t = jax.jvp(_predictor(kadv, grid), (u,), (v,))  # the primitive's JVP rule
    assert _tree_rel(got_p, want_p) <= 1e-12 and _tree_rel(got_t, want_t) <= 1e-12


@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_adjoint_dot_product(kadv, ndim):
    grid = _grid(ndim)
    rng = np.random.default_rng(120 + ndim)
    u, v, w = (_fields(grid, rng, jnp.float64) for _ in range(3))
    tv = kadv.predictor_tangent(u, v, grid.h, NU, DT)
    aw = kadv.predictor_adjoint(u, w, grid.h, NU, DT)
    lhs, rhs = _dot(tv, w), _dot(v, aw)
    assert abs(lhs - rhs) <= ADJOINT_TOL * abs(lhs), (lhs, rhs)


@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_vjp_matches_reference(kadv, ndim):
    grid = _grid(ndim)
    rng = np.random.default_rng(130 + ndim)
    u, w = (_fields(grid, rng, jnp.float64) for _ in range(2))
    got = jax.vjp(_predictor(kadv, grid), u)[1](w)
    want = jax.vjp(_reference_predictor(kadv, grid), u)[1](w)
    assert _tree_rel(got, want) <= 1e-12


def test_advect_gradient_finite_difference(kadv):
    grid = _grid(2)
    rng = np.random.default_rng(140)
    u, w, v = (_fields(grid, rng, jnp.float64) for _ in range(3))

    def loss(u):
        return sum(jnp.sum(jnp.sin(f) * c) for f, c in zip(_predictor(kadv, grid)(u), w))

    directional = _dot(jax.grad(loss)(u), v)
    eps = 1e-6
    plus = tuple(a + eps * b for a, b in zip(u, v))
    minus = tuple(a - eps * b for a, b in zip(u, v))
    fd = (float(loss(plus)) - float(loss(minus))) / (2.0 * eps)
    assert abs(fd - directional) <= 1e-6 * abs(directional), (fd, directional)


def test_advect_is_deterministic_and_vmap_equals_single_runs_bitwise(kadv):
    grid = _grid(2)
    rng = np.random.default_rng(150)
    envs = 4
    us = [_fields(grid, rng, jnp.float32) for _ in range(envs)]
    ws = [_fields(grid, rng, jnp.float32) for _ in range(envs)]
    stack = lambda xs: jax.tree.map(lambda *a: jnp.stack(a), *xs)

    def all_three(u, w):
        return (kadv.predictor(u, grid.h, NU, DT), kadv.predictor_tangent(u, w, grid.h, NU, DT),
                kadv.predictor_adjoint(u, w, grid.h, NU, DT))

    batched = jax.tree.map(np.asarray, jax.jit(jax.vmap(all_three))(stack(us), stack(ws)))
    again = jax.tree.map(np.asarray, jax.jit(jax.vmap(all_three))(stack(us), stack(ws)))
    jax.tree.map(np.testing.assert_array_equal, batched, again)
    single = jax.jit(all_three)
    for k in range(envs):
        one = jax.tree.map(np.asarray, single(us[k], ws[k]))
        jax.tree.map(lambda b, s: np.testing.assert_array_equal(b[k], s), batched, one)


def _advect_movers(ndim, dtype, mode, pipe_only=False):
    """Movers of kernel A that run this case. R = 8 runs the 2D forward only; the
    3D float64 tangent and adjoint with R = 4 would stage 256 KB per pipe block,
    more than an SM has, so pipe_r4 is left out there (its launcher refuses it)."""
    movers = ["pipe", "pipe_r2", "pipe_r4"]
    if not pipe_only:
        movers = ["pack", "rows", "rows2", "rows4"] + movers
    if ndim == 2 and mode == "forward":
        movers += ["pipe_r8"] if pipe_only else ["rows8", "pipe_r8"]
    if ndim == 3 and dtype == jnp.float64 and mode != "forward":
        movers.remove("pipe_r4")
    return tuple(movers)


# several thread blocks of every mover in every direction, the rows mover included
ADVECT_BLOCKS = {2: (136, 72), 3: (24, 36, 20)}


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_movers_agree_bitwise(kadv, ndim, blocks, dtype):
    """Every data movement gives the bits of the scalar mover, on one block and on many."""
    grid = Grid(ADVECT_BLOCKS[ndim], 2.0 * np.pi / ADVECT_BLOCKS[ndim][0]) if blocks else _grid(ndim)
    rng = np.random.default_rng(160 + ndim)
    u, v = (_fields(grid, rng, dtype) for _ in range(2))
    cases = {"forward": lambda m: kadv.predictor(u, grid.h, NU, DT, mover=m),
             "tangent": lambda m: kadv.predictor_tangent(u, v, grid.h, NU, DT, mover=m),
             "adjoint": lambda m: kadv.predictor_adjoint(u, v, grid.h, NU, DT, mover=m)}
    for mode, fn in cases.items():
        scalar = jax.tree.map(np.asarray, jax.jit(lambda: fn("scalar"))())
        for mover in _advect_movers(ndim, dtype, mode):
            other = jax.tree.map(np.asarray, jax.jit(lambda: fn(mover))())
            jax.tree.map(np.testing.assert_array_equal, scalar, other)
    if blocks:  # and the default mover still matches the reference across blocks
        got = jax.jit(_predictor(kadv, grid))(u)
        assert _tree_rel(got, _reference_predictor(kadv, grid)(u)) <= FORWARD_TOL[dtype]


@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_grad_under_vmap(kadv, ndim):
    """vmap of grad and grad of a vmapped sum agree with the reference.

    The third check transposes a vmapped tangent whose direction ``v`` is shared
    by every environment: the kernel broadcasts ``v``, so its cotangent is the
    sum over the environments (``_primitive.unbroadcast``).
    """
    grid = _grid(ndim)
    rng = np.random.default_rng(170 + ndim)
    envs = 3
    u, w = (tuple(jnp.asarray(rng.standard_normal((envs,) + grid.shape)) for _ in range(ndim))
            for _ in range(2))
    v0 = _fields(grid, rng, jnp.float64)
    kernel, ref = _predictor(kadv, grid), _reference_predictor(kadv, grid)

    def loss(fn, u, w):
        return sum(jnp.sum(jnp.sin(f) * c) for f, c in zip(fn(u), w))

    def per_env(fn):
        return jax.vmap(jax.grad(lambda u, w: loss(fn, u, w)))(u, w)

    def total(fn):
        return jax.grad(lambda u: jnp.sum(jax.vmap(lambda a, b: loss(fn, a, b))(u, w)))(u)

    def shared_direction(fn):
        tangents = lambda v: jax.vmap(lambda a: jax.jvp(fn, (a,), (v,))[1])(u)
        return jax.linear_transpose(tangents, v0)(w)

    assert _tree_rel(per_env(kernel), per_env(ref)) <= 1e-12
    assert _tree_rel(total(kernel), total(ref)) <= 1e-12
    assert _tree_rel(shared_direction(kernel), shared_direction(ref)) <= 1e-12


# ---- kernel B: red-black Gauss-Seidel smoother ------------------------------

@pytest.fixture(scope="module")
def ksm():
    from fluidcraft.cuda.kernels import smoother as module
    return module


def _weights(grid, rng, dtype, kind):
    """Face weights: the BDIM mu0 of a ball (with dead cells inside), or random in (0.05, 1)."""
    if kind == "measured":
        return _immersion(grid, rng, dtype, "measured").mu0
    return tuple(jnp.asarray(rng.uniform(0.05, 1.0, grid.shape), dtype) for _ in range(grid.ndim))


SMOOTHER_CASES = [(2, s) for s in (1, 2, 3, 4)] + [(3, s) for s in (1, 2)]


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("kind", ["measured", "random"])
@pytest.mark.parametrize("ndim,sweeps", SMOOTHER_CASES)
def test_smooth_forward_matches_reference(ksm, ndim, sweeps, kind, dtype):
    grid = _grid(ndim)
    rng = np.random.default_rng(200 + 10 * ndim + sweeps)
    mu = _weights(grid, rng, dtype, kind)
    x, g = _fields(grid, rng, dtype, 2)
    if kind == "measured":
        dead = np.asarray(ksm_dead(mu))
        assert dead.any() and not dead.all()  # the ball has dead cells inside
    for red_first in (True, False):
        got = jax.jit(lambda x, g: ksm.smooth(x, g, mu, grid.h, sweeps, red_first))(x, g)
        want = ksm.reference_smooth(x, g, mu, grid.h, sweeps, red_first)
        assert got.dtype == dtype and got.shape == grid.shape
        err = _rel(got, want)
        assert err <= FORWARD_TOL[dtype], (red_first, err)


def ksm_dead(mu):
    from fluidcraft.ref.poisson import dead_cells
    return dead_cells(mu)


@pytest.mark.parametrize("ndim,sweeps", SMOOTHER_CASES)
def test_smooth_adjoint_dot_product(ksm, ndim, sweeps):
    grid = _grid(ndim)
    rng = np.random.default_rng(300 + 10 * ndim + sweeps)
    mu = _weights(grid, rng, jnp.float64, "measured")
    x, g, w = _fields(grid, rng, jnp.float64, 3)
    for red_first in (True, False):
        forward = ksm.smooth(x, g, mu, grid.h, sweeps, red_first)
        xbar, gbar = ksm.smooth_adjoint(w, mu, grid.h, sweeps, red_first)
        lhs = float(jnp.vdot(forward, w))
        rhs = float(jnp.vdot(x, xbar)) + float(jnp.vdot(g, gbar))
        assert abs(lhs - rhs) <= ADJOINT_TOL * abs(lhs), (red_first, lhs, rhs)


@pytest.mark.parametrize("sweeps", [1, 2, 4])
def test_smooth_adjoint_in_g_is_the_reversed_colour_order(ksm, sweeps):
    """With x = 0 the smoother is symmetric up to the colour order: S_rb^T = S_br."""
    grid = _grid(2)
    rng = np.random.default_rng(400 + sweeps)
    mu = _weights(grid, rng, jnp.float64, "measured")
    (w,) = _fields(grid, rng, jnp.float64, 1)
    _, gbar = ksm.smooth_adjoint(w, mu, grid.h, sweeps, red_first=True)
    reversed_order = ksm.smooth(jnp.zeros_like(w), w, mu, grid.h, sweeps, red_first=False)
    assert _rel(gbar, reversed_order) <= 1e-12


@pytest.mark.parametrize("ndim,sweeps", [(2, 2), (3, 1)])
def test_smooth_jvp_and_vjp_match_reference(ksm, ndim, sweeps):
    grid = _grid(ndim)
    rng = np.random.default_rng(500 + ndim)
    mu = _weights(grid, rng, jnp.float64, "measured")
    x, g, tx, tg, w = _fields(grid, rng, jnp.float64, 5)
    kernel = lambda x, g: ksm.smooth(x, g, mu, grid.h, sweeps)
    ref = lambda x, g: ksm.reference_smooth(x, g, mu, grid.h, sweeps)
    got = jax.jvp(kernel, (x, g), (tx, tg))
    want = jax.jvp(ref, (x, g), (tx, tg))
    assert _tree_rel(got, want) <= 1e-12
    got = jax.vjp(kernel, x, g)[1](w)
    want = jax.vjp(ref, x, g)[1](w)
    assert _tree_rel(got, want) <= 1e-12


def test_smooth_gradient_finite_difference(ksm):
    grid = _grid(2)
    rng = np.random.default_rng(600)
    mu = _weights(grid, rng, jnp.float64, "measured")
    x, g, w, vx, vg = _fields(grid, rng, jnp.float64, 5)

    def loss(x, g):
        return jnp.sum(jnp.sin(ksm.smooth(x, g, mu, grid.h, 2)) * w)

    gx, gg = jax.grad(loss, argnums=(0, 1))(x, g)
    directional = float(jnp.vdot(gx, vx) + jnp.vdot(gg, vg))
    eps = 1e-6
    fd = (float(loss(x + eps * vx, g + eps * vg)) - float(loss(x - eps * vx, g - eps * vg))) / (2 * eps)
    assert abs(fd - directional) <= 1e-6 * abs(directional), (fd, directional)


@pytest.mark.parametrize("shared_weights", [False, True])
def test_smooth_is_deterministic_and_vmap_equals_single_runs_bitwise(ksm, shared_weights):
    grid = _grid(2)
    rng = np.random.default_rng(700)
    envs = 4
    mus = [_weights(grid, rng, jnp.float32, "random") for _ in range(envs)]
    if shared_weights:
        mus = [mus[0]] * envs
    xs = [_fields(grid, rng, jnp.float32, 2) for _ in range(envs)]

    def both(x, g, mu):
        return ksm.smooth(x, g, mu, grid.h, 3), ksm.smooth_adjoint(x, mu, grid.h, 3)

    stack = lambda xs: jax.tree.map(lambda *a: jnp.stack(a), *xs)
    mu_arg = mus[0] if shared_weights else stack(mus)
    run = jax.jit(jax.vmap(both, in_axes=(0, 0, None if shared_weights else 0)))
    batched = jax.tree.map(np.asarray, run(stack([a for a, _ in xs]), stack([b for _, b in xs]), mu_arg))
    again = jax.tree.map(np.asarray, run(stack([a for a, _ in xs]), stack([b for _, b in xs]), mu_arg))
    jax.tree.map(np.testing.assert_array_equal, batched, again)
    single = jax.jit(both)
    for k in range(envs):
        one = jax.tree.map(np.asarray, single(xs[k][0], xs[k][1], mus[k]))
        jax.tree.map(lambda b, s: np.testing.assert_array_equal(b[k], s), batched, one)


@pytest.mark.parametrize("ndim", [2, 3])
def test_smooth_grad_under_vmap(ksm, ndim):
    """vmap of grad and grad of a vmapped sum agree with the reference.

    The weights are shared by every environment (one geometry, broadcast by
    the kernel). The third check shares the initial guess as well: its
    cotangent is the sum over the environments (``_primitive.unbroadcast``).

    The loss w S^2 / 2 has the cotangent w S, linear in the output S, so the
    rounding difference of the two forward passes enters the gradient only
    relatively. With sin(S) w it is amplified by |S|: the 3D ball has a
    nearly dead cell (face weights summing to 2.3e-6), the output reaches
    1.8e5 there, and a 1e-15 relative change of S moves that gradient by
    1.5e-10 (CPU check).
    """
    grid = _grid(ndim)
    rng = np.random.default_rng(800 + ndim)
    envs = 3
    mu = _weights(grid, rng, jnp.float64, "measured")
    x, g, w = (jnp.asarray(rng.standard_normal((envs,) + grid.shape)) for _ in range(3))
    kernel = lambda x, g: ksm.smooth(x, g, mu, grid.h, 2)
    ref = lambda x, g: ksm.reference_smooth(x, g, mu, grid.h, 2)

    def loss(fn, x, g, w):
        return 0.5 * jnp.sum(w * fn(x, g) ** 2)

    def per_env(fn):
        return jax.vmap(jax.grad(lambda x, g, w: loss(fn, x, g, w), argnums=(0, 1)))(x, g, w)

    def total(fn):
        batch = lambda x, g: jnp.sum(jax.vmap(lambda a, b, c: loss(fn, a, b, c))(x, g, w))
        return jax.grad(batch, argnums=(0, 1))(x, g)

    def shared_guess(fn):
        return jax.grad(lambda x0: jnp.sum(jax.vmap(lambda b, c: loss(fn, x0, b, c))(g, w)))(x[0])

    assert _tree_rel(per_env(kernel), per_env(ref)) <= 1e-12
    assert _tree_rel(total(kernel), total(ref)) <= 1e-12
    assert _tree_rel(shared_guess(kernel), shared_guess(ref)) <= 1e-12


# ---- kernel B across tiles --------------------------------------------------
#
# The 2D grids above fit in one tile of every mover, so the region loads, the
# periodic images and the halo widths are only exercised across tiles here:
# several tiles in both directions, partial tiles at both ends, the ball's
# dead cells crossing tile edges, and every sweep count.

MULTI_TILE_2D = (100, 140)


def _multi_tile_grid():
    return Grid(MULTI_TILE_2D, 2.0 * np.pi / MULTI_TILE_2D[0])


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("sweeps", [1, 2, 3, 4])
def test_smooth_multi_tile_forward_matches_reference(ksm, sweeps, dtype):
    grid = _multi_tile_grid()
    rng = np.random.default_rng(900 + sweeps)
    mu = _weights(grid, rng, dtype, "measured")
    x, g = _fields(grid, rng, dtype, 2)
    dead = np.asarray(ksm_dead(mu))
    assert dead.any() and not dead.all()
    for red_first in (True, False):
        got = jax.jit(lambda x, g: ksm.smooth(x, g, mu, grid.h, sweeps, red_first))(x, g)
        want = ksm.reference_smooth(x, g, mu, grid.h, sweeps, red_first)
        err = _rel(got, want)
        assert err <= FORWARD_TOL[dtype], (red_first, err)


def _smoother_movers(ndim, dtype, sweeps):
    """Movers of kernel B that run this case: tile always where its shared memory fits,
    the pack and pipe movers and their tile variants (2D) where their registers fit."""
    if ndim == 3 and sweeps > (3 if dtype == jnp.float32 else 2):
        return ()
    return ("tile", "pack", "pipe") + (("pack1", "pack2", "pipe1", "pipe2") if ndim == 2 else ())


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("sweeps", [1, 2, 3, 4])
@pytest.mark.parametrize("ndim,tiles", [(2, False), (2, True), (3, False)])
def test_smooth_movers_agree_bitwise(ksm, ndim, tiles, sweeps, dtype):
    """Every data movement of the smoother gives the same bits, forward and adjoint."""
    movers = _smoother_movers(ndim, dtype, sweeps)
    if not movers:
        pytest.skip("neither mover fits this 3D case")
    grid = _multi_tile_grid() if tiles else _grid(ndim)
    rng = np.random.default_rng(1000 + 10 * ndim + sweeps)
    mu = _weights(grid, rng, dtype, "measured")
    x, g = _fields(grid, rng, dtype, 2)
    for red_first in (True, False):
        def run(mover):
            fwd = jax.jit(lambda x, g: ksm.smooth(x, g, mu, grid.h, sweeps, red_first, mover=mover))
            adj = jax.jit(lambda w: ksm.smooth_adjoint(w, mu, grid.h, sweeps, red_first, mover=mover))
            return jax.tree.map(np.asarray, (fwd(x, g), adj(x)))

        first = run(movers[0])
        for mover in movers[1:] + ("auto",):
            jax.tree.map(np.testing.assert_array_equal, first, run(mover))


@pytest.mark.parametrize("sweeps", [1, 2, 3, 4])
def test_smooth_multi_tile_adjoint(ksm, sweeps):
    """Dot-product test, the colour-order symmetry and the VJP of the reference, across tiles."""
    grid = _multi_tile_grid()
    rng = np.random.default_rng(950 + sweeps)
    mu = _weights(grid, rng, jnp.float64, "measured")
    x, g, w = _fields(grid, rng, jnp.float64, 3)
    for red_first in (True, False):
        forward = ksm.smooth(x, g, mu, grid.h, sweeps, red_first)
        xbar, gbar = ksm.smooth_adjoint(w, mu, grid.h, sweeps, red_first)
        lhs = float(jnp.vdot(forward, w))
        rhs = float(jnp.vdot(x, xbar)) + float(jnp.vdot(g, gbar))
        assert abs(lhs - rhs) <= ADJOINT_TOL * abs(lhs), (red_first, lhs, rhs)
        reversed_order = ksm.smooth(jnp.zeros_like(w), w, mu, grid.h, sweeps, not red_first)
        assert _rel(gbar, reversed_order) <= 1e-12
        want = jax.vjp(lambda x, g: ksm.reference_smooth(x, g, mu, grid.h, sweeps, red_first),
                       x, g)[1](w)
        assert _tree_rel((xbar, gbar), want) <= 1e-12


# ---- kernel B as the finest-level smoother of the multigrid V-cycle ---------

# ---- pipelined movers across many tiles per block ---------------------------
#
# The pipe movers are persistent: a block walks several tiles (kernel B) or
# slabs (kernel A) and prefetches the next one while it computes the current
# one. That path only runs when the batch has more tiles or slabs than the
# GPU holds blocks, so these tests batch many environments.

@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("ndim", [2, 3])
def test_advect_pipe_many_slabs_bitwise(kadv, ndim, dtype):
    grid = _grid(ndim)
    envs = 600 if ndim == 2 else 120
    rng = np.random.default_rng(1200 + ndim)
    u, v = (tuple(jnp.asarray(rng.standard_normal((envs,) + grid.shape), dtype) for _ in range(ndim))
            for _ in range(2))
    kw = (grid.h, NU, DT)
    runs = {
        "forward": lambda m: jax.vmap(lambda u: kadv.predictor(u, *kw, mover=m))(u),
        "tangent": lambda m: jax.vmap(lambda u, v: kadv.predictor_tangent(u, v, *kw, mover=m))(u, v),
        "adjoint": lambda m: jax.vmap(lambda u, w: kadv.predictor_adjoint(u, w, *kw, mover=m))(u, v),
    }
    for mode, run in runs.items():
        want = jax.tree.map(np.asarray, jax.jit(lambda: run("scalar"))())
        for mover in _advect_movers(ndim, dtype, mode, pipe_only=True):
            got = jax.tree.map(np.asarray, jax.jit(lambda: run(mover))())
            jax.tree.map(np.testing.assert_array_equal, want, got)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("sweeps", [1, 2, 3, 4])
@pytest.mark.parametrize("ndim", [2, 3])
def test_smooth_pipe_many_tiles_bitwise(ksm, ndim, sweeps, dtype):
    movers = tuple(m for m in _smoother_movers(ndim, dtype, sweeps) if m.startswith("pipe"))
    if not movers:
        pytest.skip("neither mover fits this 3D case")
    grid = _multi_tile_grid() if ndim == 2 else _grid(3)
    envs = 64 if ndim == 2 else 400
    rng = np.random.default_rng(1300 + 10 * ndim + sweeps)
    mu = _weights(grid, rng, dtype, "measured")  # shared by every environment
    x, g = (jnp.asarray(rng.standard_normal((envs,) + grid.shape), dtype) for _ in range(2))
    for red_first in (True, False):
        def run(mover):
            fwd = jax.vmap(lambda x, g: ksm.smooth(x, g, mu, grid.h, sweeps, red_first, mover=mover))
            adj = jax.vmap(lambda w: ksm.smooth_adjoint(w, mu, grid.h, sweeps, red_first, mover=mover))
            return jax.tree.map(np.asarray, (jax.jit(fwd)(x, g), jax.jit(adj)(x)))

        want = run("tile")
        for mover in movers:
            jax.tree.map(np.testing.assert_array_equal, want, run(mover))
