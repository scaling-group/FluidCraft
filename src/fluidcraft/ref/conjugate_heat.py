"""Conjugate heat transfer: the coefficients of a fluid with a conducting solid (reference layer).

One temperature field runs through fluid and solid; the interface conditions
(continuous temperature and heat flux) are carried by the conductivity on the
faces. The steps, the linear solve
and the diagnostics of :mod:`fluidcraft.ref.heat` read only the coefficients
(:class:`fluidcraft.ref.heat.Thermal`), so a conjugate case is another set of
coefficients, built here.

A cell cut by the interface conducts in series along the normal and in
parallel along the interface. A two-point flux has one coefficient per face;
three forms of it, a method chosen per case (``form``):

* ``"kernel"``: ``1 / (mu0 / k_f + (1 - mu0) / k_s)`` on every face with the
  kernel weight ``mu0`` of the face centre. Exact for conduction along the
  normal of an interface aligned with the grid; along the interface the
  smoothed band costs the better conductor about a cell of thickness per face.
* ``"sharp"``: a link whose two cell centres lie on different sides (a cut
  link) takes the series of its two parts, ``1 / (theta / k_f + (1 - theta) /
  k_s)`` with ``theta`` the part of the link in the fluid; every other link
  takes the conductivity of its phase. Exact for conduction along the normal
  of a plane interface at any angle; along the interface the cross-section of
  the better conductor is right to within half a cell per face.
* ``"carried"`` (default): cut links as in ``"sharp"``. Call the better
  conductor "the conductor" and ``b`` the part of a face inside it,
  ``k_par = k_hi b + k_lo (1 - b)``. A link between two conductor cells takes
  ``k_par``; a link between two cells of the other phase takes ``k_lo`` and
  gives away ``(k_hi - k_lo) b``; a cut link gives away ``max(k_par - k_series,
  0)``. What is given away goes to the nearest link between two conductor
  cells, one or two cells towards the conductor along the transverse axis
  with the largest normal component (nothing there: it is dropped). The
  conductances of a section then add up to those of the two cross-sections,
  while the conduction of the conductor along the interface never hangs on a
  cell that carries the other phase's normal temperature drop.

All three are symmetric with positive coefficients between ``k_lo`` and a
small multiple of ``k_hi``; no floor is needed.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
import numpy as np

from .bdim import kern0
from .grid import Grid
from .heat import Thermal, _check, _plane_values, boundary_faces, first_cells, side_part

FORMS = ("carried", "sharp", "kernel")
TINY = 1e-12


def series(theta, kf: float, ks: float):
    """Conductivity of a link with the part ``theta`` in the fluid and the rest in the solid."""
    return 1.0 / (theta / kf + (1.0 - theta) / ks)


def aperture(dist, transverse, h: float):
    """Part of a face on the positive side of the plane ``dist + n . x = 0``.

    ``dist`` is the signed distance of the face centre, ``transverse`` the
    absolute normal components along the axes of the face (one in 2D, two in
    3D), ``h`` the edge of the face. In 2D the part of a segment, in 3D the
    area of a square cut by a line.
    """
    dist = np.asarray(dist, dtype=np.float64)
    comps = [np.maximum(np.abs(np.asarray(c, dtype=np.float64)) * h, TINY * h) for c in transverse]
    if len(comps) == 1:
        return np.clip(0.5 + dist / comps[0], 0.0, 1.0)
    m1, m2 = np.minimum(comps[0], comps[1]), np.maximum(comps[0], comps[1])
    alpha = dist + 0.5 * (m1 + m2)
    corner = alpha * alpha / (2.0 * m1 * m2)
    middle = (alpha - 0.5 * m1) / m2
    far = 1.0 - (m1 + m2 - alpha) ** 2 / (2.0 * m1 * m2)
    return np.where(alpha <= 0.0, 0.0,
                    np.where(alpha < m1, corner,
                             np.where(alpha < m2, middle, np.where(alpha < m1 + m2, far, 1.0))))


def conductance(grid: Grid, sdf: Callable, kf: float, ks: float, form: str = "carried",
                eps_cells: float = 1.0):
    """``(kappa, info)``: the conductivity on the lower ``d``-faces of every direction, on all stored faces.

    ``sdf(points) -> (distance, normal)``, positive in the fluid. The caller
    masks the faces that carry no conduction. ``info`` holds, per direction,
    what the ``"carried"`` form moved and what found no link to go to
    (``moved``, ``dropped``: sums of conductivity over the faces that carry
    flux) and the number of cut links.
    """
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, got {form!r}")
    kf, ks, h = float(kf), float(ks), grid.h
    dc = np.asarray(sdf(grid.centres())[0], dtype=np.float64)
    kappa, info = [], {"moved": [], "dropped": [], "cut": []}
    for d in range(grid.ndim):
        df, nf = sdf(grid.faces(d))
        df = np.asarray(df, dtype=np.float64)
        nf = [np.broadcast_to(np.asarray(c, dtype=np.float64), grid.shape) for c in nf]
        carries = grid.face_mask(d)
        d_lo, d_hi = np.roll(dc, 1, axis=d), dc          # the two cells of the lower d-face
        cut = (d_lo > 0.0) != (d_hi > 0.0)
        info["cut"].append(int(np.sum(cut & carries)))
        if form == "kernel":
            kappa.append(series(np.asarray(kern0(df / (eps_cells * h)), dtype=np.float64), kf, ks))
            info["moved"].append(0.0)
            info["dropped"].append(0.0)
            continue
        in_fluid = np.abs(np.where(d_lo > 0.0, d_lo, d_hi))
        theta = np.where(cut, in_fluid / np.maximum(np.abs(d_lo) + np.abs(d_hi), 1e-300), 0.0)
        ser = series(theta, kf, ks)
        if form == "sharp":
            kappa.append(np.where(cut, ser, np.where(d_lo > 0.0, kf, ks)))
            info["moved"].append(0.0)
            info["dropped"].append(0.0)
            continue
        sign = 1.0 if kf >= ks else -1.0                 # e = sign * distance is positive in the conductor
        k_hi, k_lo = max(kf, ks), min(kf, ks)
        e_lo, e_hi = sign * d_lo, sign * d_hi
        across = [a for a in range(grid.ndim) if a != d]
        b = aperture(sign * df, [nf[a] for a in across], h)
        both = (e_lo > 0.0) & (e_hi > 0.0)
        none = ~(e_lo > 0.0) & ~(e_hi > 0.0)
        par = k_hi * b + k_lo * (1.0 - b)
        own = np.where(both, par, np.where(none, k_lo, ser))
        left = np.where(none, (k_hi - k_lo) * b, np.where(cut, np.maximum(par - ser, 0.0), 0.0))
        left = np.where(carries, left, 0.0)
        target = both & carries
        if len(across) == 1:
            axis = np.full(grid.shape, across[0])
        else:
            axis = np.where(np.abs(nf[across[0]]) >= np.abs(nf[across[1]]), across[0], across[1])
        total = float(left.sum())
        for a in across:
            towards = np.sign(sign * nf[a])
            for s in (1, -1):
                source = (axis == a) & (towards == s)
                for step in (1, 2):
                    go = source & (left > 0.0) & np.roll(target, -s * step, axis=a)
                    own = own + np.roll(np.where(go, left, 0.0), s * step, axis=a)
                    left = np.where(go, 0.0, left)
        kappa.append(own)
        info["moved"].append(total - float(left.sum()))
        info["dropped"].append(float(left.sum()))
    return tuple(kappa), info


def coefficients(grid: Grid, bc=None, sdf: Callable | None = None, kf: float = 1.0, ks: float = 1.0,
                 cf: float = 1.0, cs: float = 1.0, form: str = "carried", eps_cells: float = 1.0,
                 source=None, held=None, value=None) -> Thermal:
    """The coefficients of a fluid (``k_f``, ``c_f``) around a solid at rest (``k_s``, ``c_s``).

    ``sdf(points) -> (distance, normal)`` is positive in the fluid; ``form``
    picks the face conductivity (:func:`conductance`). The heat capacity is
    blended with the kernel weight of the cell centre, ``mu0 c_f + (1 - mu0)
    c_s``; a steady state does not depend on it. The boundary faces of a
    dirichlet side take the conductivity of the phase at the face (the kernel
    form its own formula). No cell is held by the interface; ``held`` and
    ``value`` (arrays on the grid) pin chosen cells at given temperatures, as
    the exact-solution cases do with a frame of cells.
    """
    bc = _check(grid, bc)
    h = grid.h
    if sdf is None:
        raise ValueError("a conjugate case needs the signed distance of its solid")
    kappa, _ = conductance(grid, sdf, kf, ks, form, eps_cells)
    weights = [w.astype(np.float64).copy() for w in grid.face_weights()]
    src = np.zeros(grid.shape) if source is None else np.array(source, dtype=np.float64)
    kappa = list(kappa)
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        for s, side in enumerate(sides):
            if side.kind == "dirichlet":
                edge = boundary_faces(grid, d, s) & side_part(grid, d, s, side)
                weights[d] = weights[d] + edge
                if form != "kernel":
                    at_face = np.asarray(sdf(grid.faces(d))[0], dtype=np.float64)
                    kappa[d] = np.where(edge, np.where(at_face > 0.0, float(kf), float(ks)), kappa[d])
            elif side.kind == "flux":
                src = src + np.where(first_cells(grid, d, s), _plane_values(grid, d, s, side.value) / h, 0.0)
    kappa = [k * w for k, w in zip(kappa, weights)]
    dc = np.asarray(sdf(grid.centres())[0], dtype=np.float64)
    mu = np.asarray(kern0(dc / (eps_cells * h)), dtype=np.float64)
    cap = mu * float(cf) + (1.0 - mu) * float(cs)
    interior = grid.cell_mask()
    pinned = np.zeros(grid.shape, dtype=bool) if held is None else np.asarray(held, dtype=bool) & interior
    given = np.zeros(grid.shape) if value is None else np.asarray(value, dtype=np.float64)
    free = interior & ~pinned
    return Thermal(tuple(jnp.asarray(k) for k in kappa), jnp.asarray(cap),
                   jnp.asarray(np.where(free, src, 0.0)), jnp.asarray(pinned), jnp.asarray(given),
                   jnp.asarray(free), jnp.asarray(float(cf)), jnp.asarray(float(kf)))

