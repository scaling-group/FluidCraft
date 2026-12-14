"""Coarse levels stored by blocks for the bounded pressure.

``poisson3d.block_store`` must give every cell of a whole-level hierarchy exactly the numbers of the whole level
(bit patterns), with and without the sharing of equal blocks; ``Flow3D(coarse="blocks")`` must then give the same
bits as ``coarse="whole"``. The first test runs on the CPU; the second needs ``_fluidcraft_step3d`` and a GPU.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import bounded_step3d
from fluidcraft.cuda import step3d as c3  # noqa: E402
from fluidcraft.cuda import poisson3d as p3  # noqa: E402
from fluidcraft.ref import boundary as bd  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def _rebuild(st, shape, dtype):
    """The whole level (125 coefficients, diagonal, live) as the kernels read it from a block store."""
    bs = p3.BLOCK
    nt = tuple(n // t for n, t in zip(shape, bs))
    i0, i1, i2 = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    t = ((i0 // bs[0]) * nt[1] + i1 // bs[1]) * nt[2] + i2 // bs[2]
    s = st["tslot"][t]
    off = ((i0 % bs[0]) * bs[1] + i1 % bs[1]) * bs[2] + i2 % bs[2]
    loc = np.where(s >= 0, s.astype(np.int64) * 64 + off, 0)
    wc = st["slots"] * 64
    coef = st["coef"].reshape(p3.STENCIL, max(wc, 1)) if wc else np.zeros((p3.STENCIL, 1), dtype)
    full = np.empty((p3.STENCIL,) + shape, dtype)
    for o in range(p3.STENCIL):
        full[o] = np.where(s >= 0, coef[o][loc], st["uni"][o])
    diag = np.where(s >= 0, (st["diag"] if wc else np.zeros(1, dtype))[loc], st["uni"][p3.STENCIL // 2])
    live = np.where(s >= 0, (st["live"] if wc else np.zeros(1, dtype))[loc], dtype.type(1))
    return full, diag, live


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint64 if a.dtype.itemsize == 8 else np.uint32)


@pytest.mark.parametrize("box,body", [("channel", None), ("cavity", None), ("periodic0", None),
                                      ("channel", "sphere"), ("channel", "cylinder")])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("dedup", [True, False])
def test_block_store_gives_every_cell_the_whole_level(box, body, dtype, dedup):
    grid = bounded_step3d.box_grid(box)
    if body is None:
        mu = tuple(np.asarray(w) for w in grid.face_weights())
    else:
        mu = tuple(np.asarray(m, dtype=np.float64) for m in bd.poisson_weights(bounded_step3d.body_immersion(grid, body), grid))
    hier = p3.hierarchy3d(mu, grid.h, "window", grid.periodic)
    assert hier["mode"] == "full"
    dt = np.dtype(dtype)
    checked = 0
    for k in range(1, len(hier["shapes"]) - 1):
        lev = hier["coarse"][k]
        st = p3.block_store(lev, dt, dedup=dedup)
        if st is None:
            continue
        shape = tuple(int(v) for v in lev["win"].shape[3:])
        full, diag, live = _rebuild(st, shape, dt)
        want = np.asarray(lev["win"]).reshape((p3.STENCIL,) + shape).astype(dt)
        assert np.array_equal(_bits(full), _bits(want)), (box, body, k)
        assert np.array_equal(_bits(diag), _bits(np.asarray(lev["diag"]).astype(dt))), (box, body, k)
        assert np.array_equal(_bits(live), _bits(np.asarray(lev["live"]).astype(dt))), (box, body, k)
        assert st["slots"] <= st["blocks_stored"]
        if not dedup:
            assert st["slots"] == st["blocks_stored"]
        checked += 1
    assert checked >= 1


@gpu
@pytest.mark.parametrize("box,body,outflow", [("channel", None, "all"), ("cavity", None, "all"),
                                              ("periodic0", None, "live"), ("channel", "cylinder", "weighted")])
def test_core3d_blocks_give_the_bits_of_whole_levels(box, body, outflow):
    grid, bc = bounded_step3d.box_grid(box), bounded_step3d.box_bc(box)
    imm = None if body is None else bounded_step3d.body_immersion(grid, body)
    u0 = bounded_step3d.initial_state(grid, bc)
    out = {}
    for name, kw in (("whole", {"coarse": "whole"}), ("blocks", {}), ("blocks_nodedup", {"coarse_dedup": False})):
        core = c3.Flow3D(grid, bounded_step3d.NU, bounded_step3d.DT, bc, convection="central", outflow=outflow, imm=imm, **kw, mg_dtype=np.float64)
        core.set_state(tuple(np.asarray(a) for a in u0))
        core.advance(5)
        hist = core.history(5)
        out[name] = (bounded_step3d.state_hash(*core.state()), {k: np.asarray(v).tobytes() for k, v in hist.items()},
                     core.cfg["poisson"].get("ctiled", 0))
    assert out["whole"][2] == 0 and out["blocks"][2] == 1 and out["blocks_nodedup"][2] == 1
    for name in ("blocks", "blocks_nodedup"):
        assert out[name][0] == out["whole"][0], name
        assert out[name][1] == out["whole"][1], name
