"""What runs here and what fits: the tier of this installation and the device memory a 3D case needs.

Tiers (:func:`tier`, which is :func:`fluidcraft.harness.tier.detect`): A, an H200-class GPU; B, another NVIDIA
GPU; C, no NVIDIA GPU. ``detect()["kernels"]`` says whether the 3D pressure solver runs its streaming fine level
("fast") or its generic one ("fallback": GPUs with less shared memory per block, or FLUIDCRAFT_POISSON3D_FALLBACK=1).

Memory (:func:`memory_estimate`, :func:`memory_fit`, :func:`require`): the device memory of a 3D object, cells
times the bytes per cell of its path (:data:`BYTES_PER_CELL`, measured by building the objects and reading the
device's free memory before and after). One rule everywhere: refused only when the estimate is clearly above the
GPU's total memory (more than :data:`REFUSE_FRACTION` of it), so that an estimate never stops a run that fits. The 3D
builders of ``fluidcraft.cuda`` call :func:`require` before they allocate, so that a case that cannot fit stops with
:class:`DoesNotFit` ("does not fit this GPU: needs about X GB ..., this GPU has Y GB") instead of an out-of-memory
error inside the CUDA layer. Whole catalogue cases that set up their geometry on the device (:data:`CASE_MEMORY`:
coldplate-hotspot-3d, chip-micropillars-3d) check each grid before its set-up (:func:`require_case`), record a refusal in
their report, and skip the per-object checks inside (:func:`cleared`); :func:`case_needs_gb` is the same estimate
for a case's largest grid.
"""

from __future__ import annotations

import contextlib
import math
import threading

from . import _backend

GIB = 1024.0 ** 3

# Device bytes per stored cell of each 3D path, (float32 V-cycle, float64 V-cycle), and a fixed part. Measured on the
# RTX 5070 Ti Laptop, 2026-12-08 (one process per grid, the free device memory
# before and after building the object and taking two steps; JAX's allocator, which grows in large regions, keeps what
# the builder computed with it). step3d_periodic (the 3D step on the all-periodic box): the slope between 64^3 and
# 128^3 (fixed part 1.6 GB); heat3d: the slope
# between 64^3 and 128^3 (frozen velocity, conjugate coefficients); step3d: one grid (I1 at 82, 4.7e6 cells, the
# fixed part inside: 1,271 / 1,370, an upper bound for larger grids, so not used). A path without a figure (step3d,
# rigid3d, deform3d, swim3d) makes no claim.
BYTES_PER_CELL = {
    "step3d_periodic": (511.0, 542.0),
    "heat3d": (1831.0, 1906.0),
}
FIXED_BYTES = {"step3d_periodic": 1.6e9}
# Whole catalogue cases that set up their geometry on the device (the BDIM measure of the reference layer, in JAX,
# whose allocator keeps what it took) and then run the 3D core and the temperature in the same process: (fixed bytes,
# bytes per stored cell), the set-up's peak included. Measured on two small grids each, one process per grid:
# the free device memory after the case built and stepped both solvers.
# RTX 5070 Ti Laptop, 2026-12-08: coldplate-hotspot-3d at 4 and 8 cells per channel (2.6e5 and 5.9e5 cells: 2,976
# and 2,901 bytes per cell, the fit below); chip-micropillars-3d at 1 cell per 6.25 um with 2 rows (4.2e6 cells; 4 rows
# ran out of the 12 GB).
CASE_MEMORY = {
    "coldplate-hotspot-3d": (3.5e7, 2842.0),
    # chip-micropillars-3d: 2,755 measured at 4.2e6 cells (allocator growth included); its recorded H200 run with 6.7e7
    # cells (12 rows at 3.125 um) fitted in the H200's 140 GiB, which bounds the figure by about 2,200; its quick grid
    # (8.4e6 cells) ran out of the 12 GB laptop, which bounds it from below by about 1,400
    "chip-micropillars-3d": (0.0, 1900.0),
}
# A run is refused only when its estimate exceeds this fraction of the GPU's total memory.
REFUSE_FRACTION = 0.9


def memory_estimate(cells: float, path: str = "step3d", float64_cycle: bool = False) -> int:
    """Device bytes a 3D object of ``path`` with ``cells`` stored cells needs (an estimate: the path's fixed part,
    :data:`FIXED_BYTES`, and cells times its measured bytes per cell, :data:`BYTES_PER_CELL`). KeyError for a path
    without a figure."""
    k = 1 if float64_cycle else 0
    per = BYTES_PER_CELL.get(path, (None, None))[k]
    if per is None:
        raise KeyError(f"no measured bytes per cell for {path!r}")
    return int(math.ceil(FIXED_BYTES.get(path, 0.0) + float(cells) * per))


def device_memory() -> tuple[int, int] | None:
    """(free, total) bytes of the current CUDA device, from the CUDA layer; ``None`` without it."""
    if _backend.reference_forced():
        return None
    try:
        import importlib

        free_b, total_b, _ = importlib.import_module("_fluidcraft_poisson3d").device_info()
        return int(free_b), int(total_b)
    except Exception:  # noqa: BLE001 - no module, no device: no answer
        return None


def memory_fit(cells: float, path: str = "step3d", float64_cycle: bool = False,
               free: int | None = None, total: int | None = None) -> dict:
    """``{"need_bytes", "free_bytes", "total_bytes", "fits", "message"}`` for a 3D object of ``path`` on this device
    (or with the given free and total bytes). ``fits`` is ``None`` when the device memory is not known."""
    need = memory_estimate(cells, path, float64_cycle)
    if free is None:
        dm = device_memory()
        if dm is not None:
            free, total = dm
    if free is None:
        return {"need_bytes": need, "free_bytes": None, "total_bytes": None, "fits": None,
                "message": f"needs about {need / GIB:.1f} GB of GPU memory (estimate); the device memory is not known here"}
    fits = None if total is None else not refused(need, total)
    return {"need_bytes": need, "free_bytes": free, "total_bytes": total, "fits": fits,
            "message": _message(need, free, total, f"{path}, {cells:.3g} cells", fits is not False)}


def refused(need: float, total: float) -> bool:
    """The one rule: an estimate ``need`` is refused on a GPU of ``total`` bytes only when it is clearly above it."""
    return need > REFUSE_FRACTION * total


def _message(need: int, free: int | None, total: int | None, what: str, fits: bool) -> str:
    have = (f"this GPU has {total / GIB:.1f} GB" if total else "this GPU") + \
        (f" ({free / GIB:.1f} GB free)" if free is not None else "")
    if fits:
        return f"needs about {need / GIB:.1f} GB of GPU memory (estimate for {what}), {have}"
    return (f"does not fit this GPU: needs about {need / GIB:.1f} GB of GPU memory (estimate for {what}), {have}; "
            f"a coarser grid, or a GPU with more memory")


class DoesNotFit(RuntimeError):
    """Raised before a 3D object or a case allocates, when its estimate is clearly above the GPU's total memory
    (:func:`refused`). :meth:`result` is the refusal as a record: ``{"reason": "memory", "needs_gb", "have_gb",
    "free_gb", "total_gb", "what", "message"}`` (GB = 2^30 bytes; ``have_gb`` is the total, what the rule compares)."""

    def __init__(self, need: int, free: int, total: int | None, what: str):
        super().__init__(_message(need, free, total, what, False))
        self.need_bytes, self.free_bytes, self.total_bytes, self.what = need, free, total, what

    def result(self) -> dict:
        total = None if self.total_bytes is None else round(self.total_bytes / GIB, 2)
        return {"reason": "memory", "needs_gb": round(self.need_bytes / GIB, 2), "have_gb": total,
                "free_gb": None if self.free_bytes is None else round(self.free_bytes / GIB, 2), "total_gb": total,
                "what": self.what, "message": str(self)}


_CLEARED = threading.local()


@contextlib.contextmanager
def cleared(what: str):
    """Inside: a case that :func:`require_case` has cleared runs; the per-object checks (:func:`require`) are
    skipped."""
    prev = getattr(_CLEARED, "what", None)
    _CLEARED.what = what
    try:
        yield
    finally:
        _CLEARED.what = prev


def require(cells: float, path: str = "step3d", float64_cycle: bool = False) -> None:
    """Raise :class:`DoesNotFit` when the estimate is clearly above the GPU's total memory (:func:`refused`).
    Nothing inside a cleared case (:func:`cleared`), or when the memory or the path's figure is not known."""
    if getattr(_CLEARED, "what", None) is not None:
        return
    try:
        fit = memory_fit(cells, path, float64_cycle)
    except KeyError:
        return
    if fit["fits"] is False:
        raise DoesNotFit(fit["need_bytes"], fit["free_bytes"], fit["total_bytes"], f"{path}, {cells:.3g} cells")


def case_estimate(case: str, cells: float) -> int | None:
    """Device bytes of a whole case run of :data:`CASE_MEMORY` (its set-up included) with ``cells`` stored cells on
    its grid; ``None`` for a case without a measurement."""
    m = CASE_MEMORY.get(case)
    if m is None:
        return None
    fixed, per = m
    return int(math.ceil(max(fixed, 0.0) + per * float(cells)))


def case_shape(case: str, quick: bool = True) -> tuple:
    """Stored shape of the largest grid a case of :data:`CASE_MEMORY` (a catalogue id) runs at its catalogue setting
    (the knobs' defaults, or their quick values), as its run function sets it up; :class:`KeyError` for another id."""
    from .harness import knobs

    if case not in CASE_MEMORY:
        raise KeyError(case)
    if case == "coldplate-hotspot-3d":
        from fluidcraft.cases.heat import coldplate_hotspot_3d as m
        v = knobs.values(m.KNOBS["run"], None, quick, environ={})
        _, cells, ghost = m.layout(max(v["grids"]))
    else:
        from fluidcraft.cases.heat import chip_micropillars_3d as m
        v = knobs.values(m.KNOBS["run"], None, quick, environ={})
        _, cells, ghost, _ = m.layout(max(v["grids"]), v["rows"])
    return tuple(int(c) + 2 * int(g) for c, g in zip(cells, ghost))


def case_needs_gb(case: str, quick: bool = True) -> float | None:
    """GB (2^30 bytes) a case of :data:`CASE_MEMORY` needs on its largest grid at its catalogue setting: the estimate
    :func:`require_case` refuses with (``DoesNotFit.result()["needs_gb"]``); ``None`` without a measured figure."""
    cells = 1.0
    for n in case_shape(case, quick):
        cells *= float(n)
    need = case_estimate(case, cells)
    return None if need is None else round(need / GIB, 2)


def require_case(case: str, shape, what: str | None = None) -> None:
    """Raise :class:`DoesNotFit` before a case of :data:`CASE_MEMORY` sets up a grid of stored ``shape`` whose
    estimate is clearly above the GPU's total memory (:func:`refused`). Nothing when the memory or the case's figure
    is not known."""
    cells = 1.0
    for n in shape:
        cells *= float(n)
    need = case_estimate(case, cells)
    dm = device_memory()
    if need is None or dm is None:
        return
    free, total = dm
    if refused(need, total):
        raise DoesNotFit(need, free, total, f"{what or case}, {cells:.3g} cells")


def require_shape(shape, path: str, mg_dtype=None) -> None:
    """:func:`require` for a grid of stored ``shape``; ``mg_dtype`` float64 means the float64 V-cycle (``"auto"``,
    float32 or ``None``: the float32 figure)."""
    cells = 1.0
    for n in shape:
        cells *= float(n)
    f64 = False
    try:
        import numpy as np

        f64 = mg_dtype is not None and not isinstance(mg_dtype, str) and np.dtype(mg_dtype) == np.float64
    except TypeError:
        pass
    require(cells, path, f64)
