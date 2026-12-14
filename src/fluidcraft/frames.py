"""Live frames of a run: a few pictures while it goes, a film at the end; standard library and numpy only.

A run writes frames only when ``FLUIDCRAFT_FRAMES`` names a folder (the job runner of the agent tools sets it to the job's
``frames`` folder). The solver loop calls :meth:`Frames.due` (a cheap test) at the end of each of its chunks and,
when it says yes, :meth:`Frames.add` with a 2D slice already copied to the host; the PNG is drawn by a background
thread, so the loop never waits on the encoding. The folder then holds

* ``frame_0000.npz`` (``value``: the float32 slice, ``mask``: the body, ``extent``, ``t``),
* ``frame_0000.png`` (the slice in a fixed colour scale, the body grey, a colour strip along the bottom),
* ``frames.json`` (one entry per frame: ``i, t, step, frac, wall_s, field, label, vmin, vmax, png, dt_out``, the
  last the interval between frames in time units), rewritten
  atomically after each frame,
* ``film.mp4`` at :meth:`Frames.close` when an ffmpeg is found (on the ``PATH``, or the one of ``imageio-ffmpeg``);
  without one the run page plays the PNG sequence,
* ``history.json`` (:meth:`Frames.record`): the force coefficients as the run goes, numbers only,
  ``{"series": [{"group", "label", "dt_out", "t": [...], "C_D": [...], "C_L": [...]}]}``, one series per group,
  ``dt_out`` the interval of its rows in time units, rewritten
  atomically every couple of seconds and at the end.

A process that runs several grids (a grid ladder, wall variants) gives each its own subfolder (``sub``, for example
``d16``) with its own files and film; the folder's ``frames.json`` then lists every subfolder's frames in order,
each entry with its ``group`` and its ``png`` relative to the folder (``d16/frame_0000.png``), and ``film`` naming
the group's film once it exists.

Settings (environment): ``FLUIDCRAFT_FRAME_DT`` (time units of the case between frames; when set it replaces
the two pacings below, and the wall-clock floor applies only when ``FLUIDCRAFT_FRAME_SECONDS`` is set too),
``FLUIDCRAFT_HISTORY_DT`` (time units between the rows of ``history.json``, default 0.05),
``FLUIDCRAFT_FRAME_EVERY`` (fraction of the run between frames, default 0.05),
``FLUIDCRAFT_FRAME_SECONDS`` (wall-clock seconds at least between frames, default 20),
``FLUIDCRAFT_FRAME_MAX`` (at most this many frames, default 120). The first chunk and the last one always give a
frame. The colour scale is the one the case declares, or the one of the first frame with any variation, held for
the whole run (values outside are clipped), so a film does not flicker.

Frames are pictures of the run's state and never change it: the solver's arrays are only read.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path

import numpy as np

ENV_DIR = "FLUIDCRAFT_FRAMES"
ENV_EVERY = "FLUIDCRAFT_FRAME_EVERY"
ENV_SECONDS = "FLUIDCRAFT_FRAME_SECONDS"
ENV_MAX = "FLUIDCRAFT_FRAME_MAX"
ENV_FRAME_DT = "FLUIDCRAFT_FRAME_DT"
ENV_HISTORY_DT = "FLUIDCRAFT_HISTORY_DT"
ENV_NAMES = (ENV_DIR, ENV_EVERY, ENV_SECONDS, ENV_MAX, ENV_FRAME_DT, ENV_HISTORY_DT)
HISTORY_DT = 0.05         # default interval of the force history, in time units of the case (D/U)

LONG_SIDE = 512          # a slice is downsampled to at most this many pixels on its long side
MIN_SIDE = 512           # and enlarged (by a whole factor, nearest) towards this many on its long side
STRIP = 10               # height of the colour strip under the picture, in pixels
GREY = (110, 110, 110)
BACKGROUND = (245, 245, 245)

# Colour maps as anchor tables (position, r, g, b); linear in between.
DIVERGING = ((0.0, 5, 48, 97), (0.15, 33, 102, 172), (0.3, 67, 147, 195), (0.42, 146, 197, 222),
             (0.5, 247, 247, 247), (0.58, 244, 165, 130), (0.7, 214, 96, 77), (0.85, 178, 24, 43),
             (1.0, 103, 0, 31))
SEQUENTIAL = ((0.0, 0, 0, 4), (0.15, 40, 11, 84), (0.3, 101, 21, 110), (0.45, 159, 42, 99),
              (0.6, 212, 72, 66), (0.75, 245, 125, 21), (0.9, 250, 193, 39), (1.0, 252, 255, 164))
MAPS = {"diverging": DIVERGING, "sequential": SEQUENTIAL}


def history_dt() -> float:
    """The interval of the live force history in time units: ``FLUIDCRAFT_HISTORY_DT``, default 0.05."""
    v = _float(ENV_HISTORY_DT, HISTORY_DT)
    return v if v > 0 else HISTORY_DT


def enabled() -> bool:
    return bool(os.environ.get(ENV_DIR))


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# --- pictures -------------------------------------------------------------------------------------------------

def colour(values: np.ndarray, vmin: float, vmax: float, cmap: str = "diverging") -> np.ndarray:
    """RGB bytes (``(..., 3)`` uint8) of ``values`` in the scale ``[vmin, vmax]`` (clipped)."""
    table = np.asarray(MAPS[cmap], dtype=np.float64)
    span = (vmax - vmin) or 1.0
    s = np.clip((np.asarray(values, dtype=np.float64) - vmin) / span, 0.0, 1.0)
    s = np.where(np.isfinite(s), s, 0.5)
    return np.stack([np.interp(s, table[:, 0], table[:, k]) for k in (1, 2, 3)], axis=-1).round().astype(np.uint8)


def png_bytes(rgb: np.ndarray) -> bytes:
    """A PNG file (8-bit RGB, no filter) of ``rgb`` ``(height, width, 3)`` uint8."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    hgt, wid = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(hgt))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wid, hgt, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def resample(a: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    """``a`` (2D) with its long side at most ``long_side`` (by striding; NaN-safe)."""
    a = np.asarray(a)
    step = max(1, int(np.ceil(max(a.shape) / long_side)))
    return a[::step, ::step]


def output_size(nx: int, ny: int, long_side: int = MIN_SIDE) -> tuple[int, int]:
    """``(width, height)`` in pixels of a slice of ``nx`` by ``ny`` samples: the long side ``long_side`` (a slice
    with more samples keeps its own size), both sides even."""
    scale = max(1.0, long_side / max(nx, ny))
    w, h = max(2, int(round(nx * scale))), max(2, int(round(ny * scale)))
    return w + w % 2, h + h % 2


def bilinear(a: np.ndarray, width: int, height: int) -> np.ndarray:
    """``a`` (indexed ``[x, y]``, samples at the centres of an ``nx`` by ``ny`` tiling of the extent) at the pixel
    centres of a ``width`` by ``height`` image of the same extent, bilinear, as ``[row from the top, column]``.
    NaN counts as 0."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64))
    nx, ny = a.shape
    fx = np.clip((np.arange(width) + 0.5) * nx / width - 0.5, 0.0, nx - 1.0)
    fy = np.clip((np.arange(height) + 0.5) * ny / height - 0.5, 0.0, ny - 1.0)[::-1]
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    x1, y1 = np.minimum(x0 + 1, nx - 1), np.minimum(y0 + 1, ny - 1)
    tx, ty = (fx - x0)[None, :], (fy - y0)[:, None]
    top = a[x0[None, :], y0[:, None]] * (1 - tx) + a[x1[None, :], y0[:, None]] * tx
    bot = a[x0[None, :], y1[:, None]] * (1 - tx) + a[x1[None, :], y1[:, None]] * tx
    return top * (1 - ty) + bot * ty


def pixel_centres(extent, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y)`` of the pixel centres of a ``width`` by ``height`` image of ``extent`` ``[x0, x1, y0, y1]``, as
    ``[row from the top, column]`` arrays."""
    x0, x1, y0, y1 = (float(v) for v in extent)
    xs = x0 + (np.arange(width) + 0.5) * (x1 - x0) / width
    ys = y1 - (np.arange(height) + 0.5) * (y1 - y0) / height
    return np.broadcast_to(xs[None, :], (height, width)), np.broadcast_to(ys[:, None], (height, width))


def picture(value: np.ndarray, mask, vmin: float, vmax: float, cmap: str, extent=None, sdf=None) -> np.ndarray:
    """The RGB picture of a slice indexed ``[x, y]``: x to the right, y up, about 512 px on the long side (bilinear),
    the body grey, the colour strip below.

    The body is drawn from ``sdf`` (a callable ``sdf(x, y) -> signed distance``, negative inside, in the units of
    ``extent``) at the picture's own resolution, with about one pixel of antialiasing at its edge; without one,
    from ``mask`` (the body's cells) upsampled."""
    value = np.asarray(value)
    width, height = output_size(*value.shape)
    img = colour(bilinear(value, width, height), vmin, vmax, cmap).astype(np.float64)
    alpha = None
    if sdf is not None and extent is not None:
        try:
            x, y = pixel_centres(extent, width, height)
            d = np.asarray(sdf(x, y), dtype=np.float64).reshape(height, width)
            px = (float(extent[1]) - float(extent[0])) / width
            alpha = np.clip(0.5 - d / px, 0.0, 1.0)
        except Exception:
            alpha = None
    if alpha is None and mask is not None:
        m = bilinear(np.asarray(mask, dtype=np.float64), width, height)
        alpha = np.clip((m - 0.5) * 2.0 + 0.5, 0.0, 1.0)
    if alpha is not None:
        img = img * (1.0 - alpha[..., None]) + np.asarray(GREY, dtype=np.float64) * alpha[..., None]
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    strip = colour(np.linspace(vmin, vmax, width)[None, :].repeat(STRIP, axis=0), vmin, vmax, cmap)
    gap = np.full((4, width, 3), BACKGROUND, dtype=np.uint8)
    return np.concatenate([img, gap, strip], axis=0)


# --- slices of staggered fields ---------------------------------------------------------------------------------

def vorticity_2d(ux, uy, h: float) -> np.ndarray:
    """``d_x u_y - d_y u_x`` at the corners of a staggered 2D slice (``ux[i, j]`` on the lower x-faces, ``uy`` on
    the lower y-faces), as float32. Pass host arrays (the slice only)."""
    ux = np.asarray(ux, dtype=np.float64)
    uy = np.asarray(uy, dtype=np.float64)
    w = (uy[1:, 1:] - uy[:-1, 1:]) - (ux[1:, 1:] - ux[1:, :-1])
    return (w / h).astype(np.float32)


def interior_corners(grid, axes=(0, 1)) -> tuple[slice, ...]:
    """Slices of a corner array (``vorticity_2d`` of a grid's stored slice) that keep the box, the ghost layers
    dropped; with :func:`box_extent` for its extent."""
    return tuple(slice(grid.ghost[a], grid.ghost[a] + grid.cells[a] - 1) for a in axes)


def box_extent(grid, axes=(0, 1)) -> list[float]:
    """``[x0, x1, y0, y1]`` of the samples kept by :func:`interior_corners` (the corners ``h`` to ``(n - 1) h``,
    each the centre of a tile of side ``h``) in the grid's coordinates: the box less half a cell on each side."""
    out = []
    for a in axes:
        out += [0.5 * grid.h, (grid.cells[a] - 0.5) * grid.h]
    return out


# --- the writer ---------------------------------------------------------------------------------------------------

class Frames:
    """The frames of one run. Build it with :meth:`from_env` (``None`` when frames are off), call :meth:`due`
    after each chunk of the solver loop, :meth:`add` when it says yes, and :meth:`close` at the end."""

    def __init__(self, folder: Path, field: str, label: str, cmap: str = "diverging", vrange=None,
                 every: float = 0.05, seconds: float = 20.0, max_frames: int = 120, group: str | None = None,
                 frame_dt: float | None = None):
        self.folder = Path(folder)
        self.group = group
        self.error = None
        self._body_key, self._body = None, None
        self._hist: dict[str, list] = {}
        self._hist_wall = 0.0
        self.folder.mkdir(parents=True, exist_ok=True)
        self.field, self.label, self.cmap = field, label, cmap
        self.vrange = None if vrange is None else (float(vrange[0]), float(vrange[1]))
        self.every, self.seconds, self.max_frames = float(every), float(seconds), int(max_frames)
        self.frame_dt = None if frame_dt is None else float(frame_dt)
        self.duration = None              # the run's length in time units, set by the case: for dt_out
        self.history_dt = None            # the interval of the force history actually used, set by the case
        self._last_t = None
        self.entries: list[dict] = []
        self.start = time.perf_counter()
        self._last_wall = None
        self._last_frac = None
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._work, name="fluidcraft-frames", daemon=True)
        self._thread.start()
        self.closed = False

    @classmethod
    def from_env(cls, field: str, label: str, cmap: str = "diverging", vrange=None, sub: str | None = None):
        """The writer of this run, or ``None`` when ``FLUIDCRAFT_FRAMES`` is unset. ``sub`` puts the frames in a
        subfolder (one per grid of a run with several)."""
        folder = os.environ.get(ENV_DIR)
        if not folder:
            return None
        path = Path(folder) / sub if sub else Path(folder)
        frame_dt = _float(ENV_FRAME_DT, 0.0)
        if frame_dt > 0:                  # the user's interval in time units; the wall-clock floor only if asked
            seconds = _float(ENV_SECONDS, 0.0) if os.environ.get(ENV_SECONDS) else 0.0
        else:
            frame_dt, seconds = None, _float(ENV_SECONDS, 20.0)
        return cls(path, field, label, cmap, vrange, every=_float(ENV_EVERY, 0.05), seconds=seconds,
                   max_frames=int(_float(ENV_MAX, 120)), group=sub, frame_dt=frame_dt)

    @property
    def dt_out(self) -> float | None:
        """The interval between frames in time units: ``frame_dt``, or ``every`` times the run's length."""
        if self.frame_dt is not None:
            return self.frame_dt
        return None if self.duration is None else self.every * float(self.duration)

    def due(self, frac: float, last: bool = False, t: float | None = None) -> bool:
        """Whether the chunk that ends at ``frac`` (0 to 1) of the run, at time ``t``, should give a frame: the
        first one, the last one (``last``), and otherwise one per ``frame_dt`` of time (``FLUIDCRAFT_FRAME_DT``,
        when set) or one per ``every`` of the run, at least ``seconds`` of wall time apart."""
        if self.closed or len(self.entries) + self._queue.qsize() >= self.max_frames:
            return False
        if self._last_frac is None or last:
            return True
        now = time.perf_counter()
        if now - self._last_wall < self.seconds:
            return False
        if self.frame_dt is not None and t is not None and self._last_t is not None:
            return t - self._last_t >= self.frame_dt - 1e-9
        return frac - self._last_frac >= self.every - 1e-12

    def add(self, value, mask=None, extent=None, t: float | None = None, step: int | None = None,
            frac: float | None = None, label: str | None = None, sdf=None) -> None:
        """Queue one frame. ``value`` (2D, indexed ``[x, y]``) and ``mask`` (2D bool, the body) should already
        be host arrays of the slice; they are copied here and drawn by the background thread. ``sdf`` (a callable
        ``sdf(x, y)`` on host arrays, the body's signed distance in the plane, in the units of ``extent``) draws the
        body at the picture's resolution; pass the same callable each time for a body that does not move, and it is
        evaluated once."""
        value = resample(np.array(value, dtype=np.float32, copy=True))
        mask = None if mask is None else resample(np.array(mask, dtype=bool, copy=True))
        if mask is not None and mask.shape != value.shape:
            mask = mask[:value.shape[0], :value.shape[1]]
            if mask.shape != value.shape:
                mask = None
        now = time.perf_counter()
        self._last_wall, self._last_frac, self._last_t = now, (frac if frac is not None else 0.0), t
        self._queue.put({"value": value, "mask": mask, "extent": extent, "sdf": sdf, "t": t, "step": step,
                         "frac": frac,
                         "wall_s": now - self.start, "label": label or self.label})

    def _scale(self, value: np.ndarray) -> tuple[float, float] | None:
        if self.vrange is not None:
            return self.vrange
        finite = value[np.isfinite(value)]
        if finite.size == 0:
            return None
        if self.cmap == "diverging":
            m = float(np.percentile(np.abs(finite), 99.5))
            return (-m, m) if m > 0 else None
        lo, hi = float(np.percentile(finite, 0.5)), float(np.percentile(finite, 99.5))
        if hi <= lo:
            return None
        pad = 0.05 * (hi - lo)
        return lo - pad, hi + pad

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return
            try:
                self._write(job)
            except Exception as e:                     # a picture must never stop the run
                with self._lock:
                    self.error = f"{type(e).__name__}: {e}"
            finally:
                self._queue.task_done()

    def _write(self, job: dict) -> None:
        if self.vrange is None:
            scale = self._scale(job["value"])
            if scale is not None:
                self.vrange = scale                    # held from the first frame with any variation
        vmin, vmax = self.vrange if self.vrange is not None else (-1.0, 1.0)
        i = len(self.entries)
        stem = f"frame_{i:04d}"
        extent = None if job["extent"] is None else [float(x) for x in np.ravel(job["extent"])]
        np.savez(self.folder / f"{stem}.npz", value=job["value"],
                 mask=job["mask"] if job["mask"] is not None else np.zeros(0, dtype=bool),
                 extent=np.asarray(extent if extent else [], dtype=np.float64),
                 t=np.asarray(np.nan if job["t"] is None else job["t"], dtype=np.float64))
        tmp = self.folder / f"{stem}.png.tmp"
        sdf = job.get("sdf")
        if sdf is not None:
            if self._body_key is not sdf:              # the same object: a body that does not move (kept alive here)
                self._body_key, self._body = sdf, _cached(sdf)
            sdf = self._body
        tmp.write_bytes(png_bytes(picture(job["value"], job["mask"], vmin, vmax, self.cmap, extent, sdf)))
        os.replace(tmp, self.folder / f"{stem}.png")
        self.entries.append({"i": i, "t": job["t"], "step": job["step"], "frac": job["frac"],
                             "wall_s": round(job["wall_s"], 3), "field": self.field, "label": job["label"],
                             "vmin": vmin, "vmax": vmax, "png": f"{stem}.png", "extent": extent,
                             "dt_out": self.dt_out})
        self._index()

    def _index(self, film: str | None = None) -> None:
        _write_json(self.folder / "frames.json", [dict(e, film=film) for e in self.entries] if film else self.entries)
        if self.group:                                 # the parent folder lists every group's frames
            parent = self.folder.parent / "frames.json"
            try:
                old = json.loads(parent.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = []
            mine = [dict(e, group=self.group, png=f"{self.group}/{e['png']}",
                         **({"film": f"{self.group}/{film}"} if film else {})) for e in self.entries]
            _write_json(parent, [e for e in old if e.get("group") != self.group] + mine)

    def record(self, t: float, **values) -> None:
        """One row of the force history (``C_D=..., C_L=...``) at time ``t``: numbers only, kept in memory and
        written to ``history.json`` at most every 2 s of wall time and at :meth:`close`."""
        self._hist.setdefault("t", []).append(float(t))
        for k, v in values.items():
            self._hist.setdefault(k, []).append(None if v is None or not np.isfinite(v) else float(v))
        now = time.perf_counter()
        if now - self._hist_wall >= 2.0:
            self._hist_wall = now
            self._write_history()

    def _write_history(self) -> None:
        if not self._hist:
            return
        top = self.folder.parent if self.group else self.folder
        path = top / "history.json"
        try:
            old = json.loads(path.read_text(encoding="utf-8")).get("series", [])
        except (OSError, ValueError, AttributeError):
            old = []
        mine = dict({"group": self.group, "label": self.label, "dt_out": self.history_dt}, **self._hist)
        try:
            _write_json(path, {"series": [s for s in old if s.get("group") != self.group] + [mine]})
        except OSError:
            pass

    def close(self, film: bool = True, fps: int = 8) -> dict:
        """Draw the queued frames, then (``film``) put them together as ``film.mp4`` when an ffmpeg is found.
        Returns ``{"frames": n, "film": name or None, "why": ...}``."""
        if self.closed:
            return {"frames": len(self.entries), "film": None}
        self._write_history()
        self.closed = True
        self._queue.put(None)
        self._thread.join()
        out = {"frames": len(self.entries), "film": None}
        if film and len(self.entries) >= 2:
            out.update(make_film(self.folder, fps))
            if out.get("film"):
                self._index(out["film"])
        return out


def _cached(sdf):
    """``sdf`` evaluated once per grid of points (a body that does not move between frames)."""
    memo = {}

    def f(x, y):
        key = (x.shape, float(x.flat[0]), float(y.flat[0]), float(x.flat[-1]), float(y.flat[-1]))
        if key not in memo:
            memo.clear()
            memo[key] = np.asarray(sdf(np.ascontiguousarray(x), np.ascontiguousarray(y)), dtype=np.float64)
        return memo[key]

    return f


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def ffmpeg() -> str | None:
    """An ffmpeg executable: the one on the ``PATH``, or the one ``imageio-ffmpeg`` ships, or ``None``."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def film_fps(frames: int, fps: int = 8) -> int:
    """Frames per second of a film of ``frames`` pictures: at most ``fps``, and slow enough that a short run still
    plays for about four seconds or more (7 frames at 2 per second, not under one second at 8)."""
    return max(1, min(int(fps), -(-int(frames) // 4) if frames else int(fps)))


def make_film(folder: Path, fps: int = 8) -> dict:
    """``film.mp4`` in ``folder`` from its ``frame_%04d.png`` (H.264, yuv420p), or the reason there is none."""
    exe = ffmpeg()
    if exe is None:
        return {"film": None, "why": "no ffmpeg found: the run page plays the PNG frames"}
    folder = Path(folder)
    n = len(list(folder.glob("frame_[0-9][0-9][0-9][0-9].png")))
    fps = film_fps(n, fps)
    # H.264 in yuv420p with even dimensions and the index up front: plays in every browser
    cmd = [exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(folder / "frame_%04d.png"),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(folder / "film.mp4.tmp.mp4")]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        return {"film": None, "why": f"ffmpeg failed: {type(e).__name__}"}
    if r.returncode != 0:
        return {"film": None, "why": "ffmpeg failed: " + r.stderr.decode(errors="replace")[-300:]}
    os.replace(folder / "film.mp4.tmp.mp4", folder / "film.mp4")
    return {"film": "film.mp4"}
