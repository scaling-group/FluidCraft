"""Python side of the IB markers on the 3D step (``IbMarkers`` of ``_fluidcraft_step3d``).

``Markers3D(grid, capacity)`` takes a :class:`fluidcraft.ref.grid.Grid` or anything with its ``shape``, ``ghost``,
``periodic``, ``h`` (3D, stored shape with ghosts; a 2D case is ``shape[0] = 1``, periodic along axis 0); ``interp(X, u)``
and ``spread(X, F)`` return E u (m x 3) and E^T F (three face fields) as numpy arrays, the arithmetic of
:class:`fluidcraft.ref.markers.ib.Transfer`.
"""

from __future__ import annotations

import numpy as np

from ..ref.grid import Grid


def _ext():
    from .step3d import extension
    ext = extension()
    if ext is None or not hasattr(ext, "IbMarkers"):
        raise RuntimeError("the CUDA extension _fluidcraft_step3d with IbMarkers is not built")
    return ext


class Markers3D:
    def __init__(self, grid: Grid, capacity: int):
        if grid.ndim != 3:
            raise ValueError("the 3D step is 3D (a 2D case is n[0] = 1, periodic along axis 0)")
        self.grid = grid
        self._m = _ext().IbMarkers(list(grid.shape), list(grid.ghost), [int(p) for p in grid.periodic], grid.h,
                                    int(capacity))

    def set_positions(self, X) -> None:
        self._m.set_positions(np.ascontiguousarray(np.asarray(X, dtype=np.float64).reshape(-1, 3)))

    def interp(self, u) -> np.ndarray:
        a = [np.ascontiguousarray(np.asarray(c, dtype=np.float64)) for c in u]
        return np.asarray(self._m.interp(*a)).reshape(-1, 3)

    def spread(self, F) -> tuple:
        f = self._m.spread(np.ascontiguousarray(np.asarray(F, dtype=np.float64).reshape(-1)))
        return tuple(np.asarray(c).reshape(self.grid.shape) for c in f)


class MarkerIB2D:
    """The marker IB coupler on the 3D step (``IbCoupler``) for a 2D case on
    n[0] = 8 periodic planes (every field uniform along axis 0; each marker as 4 device copies with one force, at
    x0 = h, 3h, 5h, 7h, where the Roma weights along axis 0 are 1/2 on two planes, so the device's E^T is half the
    2D one, its E (averaged over the copies) the 2D one, and its F twice the 2D one: the table and c0 go in halved,
    the forces come out halved, all in 2D units here): a host-driven :class:`fluidcraft.cuda.step3d.Flow3D` that hands every stage's pressure solve to the
    coupler (one FGMRES(m) on (phi, F), the scheme of :mod:`fluidcraft.ref.markers.block_fgmres`).

    ``grid``: the planes (``shape[0]`` even, periodic along axis 0); ``X`` (M, 2): marker positions along axes 1
    and 2; ``table``: a :class:`fluidcraft.ref.markers.lattice_green.Table` (2D, the same h). ``structure``: None (prescribed markers,
    :meth:`set_markers`) or a dict with ``beam`` (the arguments of ``IbBeam``: node_xy, node_theta, elements, EA, GA,
    EI, rhoA, rhoI, fixed), ``mass`` (nq x nq), ``load`` (nq), ``marker_dofs`` (M, 2), ``rho_inf``, ``rho_f``,
    ``nl_tol``, ``nl_maxit``. Other keywords go to Flow3D.
    """

    def __init__(self, grid: Grid, nu: float, dt: float, bc, X, active, table, *, tol: float = 1e-6, m: int = 10,
                 max_cycles: int = 20, structure=None, compatible: bool = True, outflow: str = "live", **kw):
        from . import step3d as c3
        if grid.ndim != 3 or grid.shape[0] % 2 or not grid.periodic[0]:
            raise ValueError("2D cases only: n[0] even and periodic")
        X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
        M = X.shape[0]
        self.core = c3.Flow3D(grid, nu, dt, bc, outflow=outflow, mg_dtype=np.float64, compatible=compatible,
                              host=True, module_solve=True, prepare=False, **kw)
        resp = 0.5 * np.asarray(table.responses, dtype=np.float64)   # B~ of the plane pair: half the 2D one
        d = {"n": [int(v) for v in grid.shape], "ghost": [int(v) for v in grid.ghost],
             "periodic": [int(p) for p in grid.periodic], "h": float(grid.h), "compatible": int(bool(compatible)),
             "markers": int(M), "active": [int(bool(a)) for a in np.asarray(active)],
             "tol": float(tol), "m": int(m), "max_cycles": int(max_cycles),
             "table_q": int(table.q), "table_radius": float(table.radius),
             "table_shape": [int(v) for v in table.box.shape], "table_ghost": [int(v) for v in table.box.ghost],
             "table_centre": [float(v) for v in table.centre], "table_responses": resp.ravel().tolist()}
        self.structure = structure is not None
        if structure is not None:
            from ..ref.structures import solid
            b = structure["beam"]
            g = solid.galpha(float(structure["rho_inf"]))
            h = float(grid.h)
            d.update({"structure": 1, "node_xy": list(map(float, b["node_xy"])),
                      "node_theta": list(map(float, b["node_theta"])), "elements": list(map(int, b["elements"])),
                      "EA": float(b["EA"]), "GA": float(b["GA"]), "EI": float(b["EI"]), "rhoA": float(b["rhoA"]),
                      "rhoI": float(b["rhoI"]), "fixed": list(map(int, b["fixed"])), "rho_inf": float(structure["rho_inf"]),
                      "mass": np.asarray(structure["mass"], dtype=np.float64).ravel().tolist(),
                      "load": np.asarray(structure["load"], dtype=np.float64).ravel().tolist(),
                      "marker_dofs": np.asarray(structure["marker_dofs"]).astype(int).ravel().tolist(),
                      "am": g["am"], "af": g["af"], "gamma": g["gamma"], "beta": g["beta"], "dt": float(dt),
                      "c0": 0.5 * float(structure.get("rho_f", 1.0)) * h * h / float(dt),
                      "nl_tol": float(structure.get("nl_tol", 1e-7)), "nl_maxit": int(structure.get("nl_maxit", 20)),
                      "block3": int(bool(structure.get("block3", False)))})
        self.c = _ext().IbCoupler(self.core.s, d)
        self.core.prepare()
        self.M = M
        if structure is None:
            self.set_markers(X, np.zeros_like(X))

    def set_markers(self, X, V) -> None:
        self.c.set_markers(np.asarray(X, dtype=np.float64).ravel().tolist(),
                           np.asarray(V, dtype=np.float64).ravel().tolist())

    def set_structure(self, q, v, a) -> None:
        self.c.set_structure(*[np.asarray(x, dtype=np.float64).ravel().tolist() for x in (q, v, a)])

    def structure_state(self):
        return tuple(np.asarray(x) for x in self.c.structure())

    def forces(self, stage: int) -> np.ndarray:
        """The 2D marker unknowns F1 (stage 0) or F2 (stage 1): half the device's."""
        return 0.5 * np.asarray(self.c.forces(int(stage))).reshape(-1, 2)

    def set_forces(self, F2) -> None:
        self.c.set_forces((2.0 * np.asarray(F2, dtype=np.float64)).ravel().tolist())

    def last(self) -> dict:
        s1, k2, rel, vc, rt, nl, conv = self.c.last()
        return {"stage1_krylov": int(s1), "krylov": list(k2), "rel": list(rel), "vcycles": int(vc),
                "true_residual": float(rt), "nonlinear": int(nl), "converged": bool(conv)}
