"""B2N on its smoke-test grid, and bitwise reproducibility of the nested solver across processes."""

import os
import subprocess
import sys
import textwrap

import numpy as np

from fluidcraft.cases.flows import schaefer_turek_nested_2d


def test_nested_channel_cylinder_smoke():
    """The coarse channel (30 cells across) with one patch at D/h = 14.6 around the cylinder, c1 immersion."""
    sim = schaefer_turek_nested_2d.simulate(-1, "2D-1", t_end=0.3)
    assert sim["finite"]
    assert abs(sim["net_outflux"]) < 1e-12
    assert sim["max_div"] < 1e-8
    # early in the impulsive start the drag is above its steady value (5.58); 6.68 on a CPU node
    assert 3.0 < sim["c_d"][-1] < 20.0, sim["c_d"][-1]
    assert abs(sim["c_l"][-1]) < 1.0
    assert np.max(sim["iterations"]) <= 15
    for name, series in sim["delta_p_series"].items():
        assert series["v"][-1] > 0.0, (name, series["v"][-1])


_REPRODUCE = textwrap.dedent("""
    import hashlib
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    from fluidcraft.cases.flows import schaefer_turek_nested_2d
    from fluidcraft.ref import nested
    from fluidcraft.ref.grid import Grid

    nst = nested.nest(Grid.periodic_box(32, 2), [((8, 8), (16, 16)), ((8, 8), (16, 16))])
    rng = np.random.default_rng(3)
    u = [tuple(jnp.asarray(rng.standard_normal(g.shape)) for _ in range(2)) for g in nst.grids]
    run = jax.jit(lambda u, mu: nested.CompositeProjection(nst, mu, tol=1e-10).project(u)[0])
    v = run(u, nested.poisson_weights(nst))
    sim = schaefer_turek_nested_2d.simulate(-1, "2D-1", t_end=0.05)
    print(hashlib.sha256(b"".join(np.asarray(c).tobytes() for level in v for c in level)).hexdigest(),
          hashlib.sha256(np.asarray(sim["c_d"]).tobytes() + np.asarray(sim["delta_p"]).tobytes()).hexdigest())
""")


def test_nested_results_are_bitwise_reproducible_across_processes():
    # every process compiles anew, so an order chosen by the compiler or by timing shows up here
    env = dict(os.environ)
    runs = [subprocess.run([sys.executable, "-c", _REPRODUCE], capture_output=True, text=True,
                           check=True, env=env).stdout.split()[-2:] for _ in range(2)]
    assert runs[0] == runs[1], runs
