"""Fixed-order sums with the tree of :func:`fluidcraft.ref.ops.fixed_sum`, in fewer passes.

``ops.fixed_sum`` pads the summed direction to a power of two ``2^L`` and
folds it in halves ``L`` times, one slice-and-add per level. :func:`fixed_sum`
here builds the same tree ``group`` levels at a time: the direction is cut
into ``2^g`` equal slices and the slices are added in the order the ``g``
folds would add them (slice ``r`` with slice ``r + 2^(g-1)``, and so on), as
one expression, which XLA emits as one kernel. Every partial sum is the same
pair of the same operands as in ``ops.fixed_sum``, so on a materialized
input the result has the same bits (``tests/suite/test_swimmer_step2d.py``). A product that
XLA fuses into the sum is contracted into multiply-adds, and how depends on
the expression around it: on a CPU the grouped
tree then differed from ``ops.fixed_sum`` by up to 1e-13 on a 2048 x 768
sum of products, and still by 7e-15 in one of six cases with the first fold
kept on its own. So this is a different-bits, opt-in replacement where
products are fused, used by the fast paths only.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

GROUP = 5


def fixed_sum(x, axis=None, group: int = GROUP):
    """``ops.fixed_sum(x, axis)`` with ``group`` levels of the fold per expression."""
    if axis is None:
        x, axis = x.ravel(), 0
    n = x.shape[axis]
    size = 1 << max(0, (n - 1).bit_length())
    if size != n:
        pad = [(0, 0)] * x.ndim
        pad[axis] = (0, size - n)
        x = jnp.pad(x, pad)
    levels = size.bit_length() - 1
    if levels > 0:
        # the first fold alone, as ops.fixed_sum writes it: a product fused into it is
        # contracted the same way (a multiply-add), so the bits stay the same
        half = x.shape[axis] // 2
        x = jax.lax.slice_in_dim(x, 0, half, axis=axis) + jax.lax.slice_in_dim(x, half, 2 * half,
                                                                                axis=axis)
        levels -= 1
    while levels > 0:
        g = min(group, levels)
        m = x.shape[axis] >> g
        parts = [jax.lax.slice_in_dim(x, r * m, (r + 1) * m, axis=axis) for r in range(1 << g)]
        while len(parts) > 1:
            half = len(parts) // 2
            parts = [parts[i] + parts[i + half] for i in range(half)]
        x = parts[0]
        levels -= g
    return jnp.squeeze(x, axis=axis)


def dot(a, b, vol, summer=fixed_sum):
    """``vol * sum_d sum(a_d * b_d)`` of two tuples of fields (``free_body._dot`` with ``summer``)."""
    return vol * sum(summer(x * y) for x, y in zip(a, b))


def momentum_free(udef, modes, weight, vol, summer=fixed_sum):
    """:func:`fluidcraft.ref.free_body.momentum_free` with the sums of ``summer``."""
    m = len(modes)
    mass = jnp.stack([jnp.stack([dot(modes[j], tuple(w * c for w, c in zip(weight, modes[k])), vol,
                                     summer) for k in range(m)]) for j in range(m)])
    p = jnp.stack([dot(modes[j], tuple(w * c for w, c in zip(weight, udef)), vol, summer)
                   for j in range(m)])
    c = jnp.linalg.solve(mass, p)
    out = tuple(udef[d] - sum(c[k] * modes[k][d] for k in range(m)) for d in range(len(udef)))
    return out, c, mass
