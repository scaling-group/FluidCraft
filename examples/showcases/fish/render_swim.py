#!/usr/bin/env python
"""Pictures and movies of 3D swims from frame files.

    python examples/showcases/fish/render_swim.py PATH [options]

PATH is a run folder (frames in ``PATH/frames/<name>/frame_*.npz``, as ``fluidcraft.cases.bodies.eel_movie_3d`` writes
them), a folder of frame files, one frame file, or a stored 3D velocity field (``u0, u1, u2, h`` and
optionally ``sdf``; periodic or not, see ``--periodic``, ``--centre``, ``--unit``, ``--title``), which
``src/fluidcraft/cases/common/field_frames_3d.py`` turns into a frame first. For every set of frames:

* stills of the last frame (or of ``--stills``) in ``<out>/figures``:
  ``_top`` (vertical vorticity on the horizontal plane of the body, in the frame that follows the
  body), ``_box`` (the same plane over the whole computational domain, in the solver's own
  coordinates), ``_iso`` (iso-surface of the Q criterion and the body surface, ray-marched, oblique
  view), ``_side`` (the same surfaces seen along y) and ``_zoom`` (cell-sized pixels near the tail
  tip with two line cuts through the strongest grid-scale oscillation);
* movies ``_top.mp4``, ``_box.mp4`` and ``_iso.mp4`` in ``<out>/movies`` when the set has several frames;
* ``<out>/figures/captions.txt``, one line per file.

Everything about the geometry (grid spacing, body centre, where each array sits, the computational
domain and whether it is periodic) is read from the frame files; nothing here knows the solver.
Needs numpy and matplotlib; the 3D views need JAX (CPU or GPU); the movies need ffmpeg
(``--ffmpeg``, ``$FLUIDCRAFT_FFMPEG``, the PATH or ``~/.local/bin/ffmpeg``; without it the PNG frames are kept).

Colour limits and the iso-level are fixed numbers (``--wlim``, ``--iso``, in units of 1/T and 1/T^2),
the same for every frame and grid unless changed on the command line.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

WLIM = 20.0             # limits of omega_z T
ISO = 3.0               # level of Q T^2
CMAP = "RdBu_r"
BODY = (0.45, 0.45, 0.45)       # the body's cross-section on the planes
BODY_3D = (0.16, 0.16, 0.16)    # the body's surface in the 3D views: dark, unlike any colour of the vortex surfaces
GROUND = (0.93, 0.93, 0.93)     # background of the 3D views
PLAIN = (0.62, 0.70, 0.80)
AMBIENT = 0.35
BASE_WIDTH = 7.09       # inches (180 mm); fonts and lines scale with the figure width
BASE_FONT, BASE_LINE = 8.0, 0.6
NOTE = ""               # --note
DPI = 200               # stills: 7.09 in at 200 dpi = 1418 pixels wide


# --------------------------------------------------------------------------- frames

class Frame:
    def __init__(self, path: str):
        self.path = path
        self.z = np.load(path)
        self.meta = json.loads(str(self.z["meta"]))
        self.h = float(self.meta["h"])
        self.unit = float(self.meta.get("length", 1.0))
        self.period = float(self.meta.get("period", 1.0))
        self.xc = np.asarray(self.meta["xc"], dtype=np.float64)
        self.ln = self.meta.get("length_name", "L")
        self.tn = self.meta.get("time_name", "T")
        self._cache = {}

    def get(self, key):
        if key not in self._cache:
            self._cache[key] = np.asarray(self.z[key])
        return self._cache[key]

    def rel(self, start: int, n: int, offset: float, e: int):
        """Coordinates of ``n`` samples in body lengths, relative to the body centre."""
        return ((int(start) + np.arange(n) + offset) * self.h - self.xc[e]) / self.unit

    @property
    def t(self) -> float:
        return float(self.meta["t"]) / self.period

    def wlabel(self) -> str:
        return r"$\omega_z\,%s$" % self.tn

    def title(self) -> str:
        """Case, Reynolds number L^2 / (nu T), grid and time: readable without a caption."""
        m = self.meta
        name = m.get("title") or ("%s   3D eel" % m.get("gait", "?"))      # the case label first
        re = ("   Re = %.0f" % (self.unit ** 2 / (float(m["nu"]) * self.period))) if m.get("nu") else ""
        return "%s%s   %s/h = %g   t = %.2f %s%s" % (name, re, self.ln, m.get("res", 0), self.t, self.tn,
                                                   ("   " + m["boundary"]) if m.get("boundary") else "")

    def zone_spans(self, axis: int, lo: float, hi: float, lab: bool = False) -> list:
        """``(a, b)`` of the damping zones along ``axis`` inside ``[lo, hi]``, with their periodic images.

        Coordinates relative to the body centre, or the solver's own (``lab``), in the length unit of the axes.
        """
        out = []
        dom = self.meta.get("domain", {})
        for z in self.meta.get("zones", []):
            if int(z["axis"]) != axis:
                continue
            c = (float(z["offset"]) + (self.xc[axis] if lab else 0.0)) / self.unit
            half = 0.5 * float(z["width"]) / self.unit
            period = dom["cells"][axis] * self.h / self.unit if dom.get("periodic", [False] * 3)[axis] else None
            for k in (range(-4, 5) if period else (0,)):
                a, b = c + k * (period or 0.0) - half, c + k * (period or 0.0) + half
                if b > lo and a < hi:
                    out.append((max(a, lo), min(b, hi)))
        return out

    def zones_text(self) -> str:
        zs = self.meta.get("zones", [])
        if not zs:
            return ""
        bits = ["%s: middle %+g %s from the body centre, %g %s thick" % (
            "xyz"[int(z["axis"])], z["offset"] / self.unit, self.ln, z["width"] / self.unit, self.ln) for z in zs]
        tau = zs[0].get("tau")
        return "damping zone of the following window (hatched) in " + "; in ".join(bits) + (
            ", damping time %g %s" % (tau / self.period, self.tn) if tau is not None else "")

    def reynolds(self) -> str:
        m = self.meta
        return ("Re = L^2/(nu T) = %.0f" % (self.unit ** 2 / (float(m["nu"]) * self.period))) if m.get("nu") else ""

    def view(self):
        """The default picture window about the body centre, in the length unit of the axes."""
        return [(v[0] / self.unit, v[1] / self.unit) for v in self.meta["view"]]

    def domain_text(self) -> str:
        dom = self.meta.get("domain")
        if dom is None:
            return "domain unknown"
        size = " x ".join("%gL" % (n * self.h / self.unit) for n in dom["cells"])
        kind = self.meta.get("boundary") or ("periodic box" if all(dom["periodic"]) else "open domain")
        return f"{kind} {size}"

    def source(self) -> str:
        m = self.meta
        bits = []
        if m.get("checkpoint"):
            bits.append("state " + m["checkpoint"])
        if m.get("run"):
            bits.append("run " + m["run"])
        if m.get("job"):
            bits.append("job " + str(m["job"]))
        if m.get("commit"):
            bits.append("frame code " + m["commit"][:7])
        return ", ".join(bits) or "source not recorded"

    @property
    def has_body(self) -> bool:
        return "sdf" in self.z.files

    def body_layer(self):
        """Signed distance on the plane of ``wz`` at the cell centres: (x, y, values); None without a body."""
        if not self.has_body:
            return None
        sdf, s = self.get("sdf"), self.get("sdf_start")
        k = int(self.meta["k_mid"]) - int(s[2])
        k = min(max(k, 0), sdf.shape[2] - 1)
        return self.rel(s[0], sdf.shape[0], 0.5, 0), self.rel(s[1], sdf.shape[1], 0.5, 1), sdf[:, :, k]


def load_frames_module():
    """``fluidcraft/cases/common/field_frames_3d.py`` of this checkout, loaded by its path (no package import, no JAX)."""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "fluidcraft_frames", os.path.join(here, os.pardir, os.pardir, os.pardir, "src", "fluidcraft", "cases", "common",
                                 "field_frames_3d.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def field_to_frame(path: str, out: str, args) -> str:
    """A frame file of the stored velocity field ``path`` (``--centre``, ``--periodic``, ``--unit``, ...)."""
    fm = load_frames_module()
    name = os.path.splitext(os.path.basename(path))[0]
    return fm.snapshot_frame(
        path, os.path.join(out, "frames", name),
        None if args.centre is None else [float(v) for v in args.centre.split(",")],
        None if args.view is None else fm.parse_view(args.view),
        tuple(v == "1" for v in args.periodic.split(",")), args.unit, args.tunit, args.title, args.nu,
        args.unit_name, args.tunit_name)


def find_sets(path: str) -> dict:
    """``name -> sorted frame files``."""
    if os.path.isfile(path):
        return {os.path.basename(os.path.dirname(os.path.abspath(path))): [path]}
    own = sorted(glob.glob(os.path.join(path, "frame_*.npz")))
    if own:
        return {os.path.basename(os.path.normpath(path)): own}
    out = {}
    for sub in sorted(glob.glob(os.path.join(path, "frames", "*"))):
        files = sorted(glob.glob(os.path.join(sub, "frame_*.npz")))
        if files:
            out[os.path.basename(sub)] = files
    return out


# --------------------------------------------------------------------------- figure layout

def style(width: float) -> dict:
    k = width / BASE_WIDTH
    lw = BASE_LINE * k
    return {"font.size": BASE_FONT * k, "axes.linewidth": lw, "xtick.major.width": lw, "ytick.major.width": lw,
            "xtick.major.size": 3.0 * k, "ytick.major.size": 3.0 * k, "lines.linewidth": lw,
            "axes.titlesize": BASE_FONT * k, "axes.labelsize": BASE_FONT * k, "font.family": "DejaVu Sans",
            "xtick.major.pad": 2.5 * k, "ytick.major.pad": 2.5 * k, "axes.titlepad": 4.0 * k,
            "hatch.linewidth": 0.5 * lw, "hatch.color": HATCH,
            "axes.labelpad": 2.5 * k, "mathtext.default": "regular"}


def new_figure(width: float, aspect: float, height: float | None = None, bar: bool = True, frame: bool = True,
               lines: int = 1):
    """A figure ``width`` inches wide with one axes of the data ``aspect`` (dy / dx) and a colour bar axes."""
    k = width / BASE_WIDTH
    left, right = (0.68 if frame else 0.1) * k, (0.85 if bar else 0.15) * k
    top, bottom = (0.3 + 0.16 * (lines - 1)) * k, (0.45 if frame else 0.1) * k
    aw = width - left - right
    ah = aw * aspect
    total = ah + top + bottom
    if height is not None:
        if total > height:
            ah = height - top - bottom
            shrink = aw - ah / aspect
            aw -= shrink
            left += 0.5 * shrink
        else:
            bottom += 0.5 * (height - total)
        total = height
    fig = plt.figure(figsize=(width, total))
    ax = fig.add_axes([left / width, bottom / total, aw / width, ah / total])
    cax = None
    if bar:
        cax = fig.add_axes([(left + aw + 0.12 * k) / width, bottom / total, 0.11 * k / width, ah / total])
    return fig, ax, cax, k


def finish(fig, path: str, args, dpi: int) -> None:
    """The note of ``--note`` in the lower left corner, then the file."""
    if getattr(args, "note", ""):
        fig.text(0.004, 0.006, args.note, ha="left", va="bottom", fontsize=0.8 * plt.rcParams["font.size"],
                 color=(0.3, 0.3, 0.3))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def colour_bar(fig, cax, wlim: float, label: str):
    sm = plt.cm.ScalarMappable(norm=Normalize(-wlim, wlim), cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(label)
    cb.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    return cb


# --------------------------------------------------------------------------- the horizontal plane

def _crop(x, lo, hi):
    keep = np.nonzero((x >= lo - 1e-9) & (x <= hi + 1e-9))[0]
    return (0, 0) if keep.size == 0 else (int(keep[0]), int(keep[-1]) + 1)


HATCH = (0.25, 0.25, 0.25)


def draw_zones(fr: Frame, ax, xlim, ylim, lab: bool = False, axes=(0, 1), label: bool = True) -> None:
    """Hatched bands where the following window damps the velocity; ``axes``: the directions of the two plot axes."""
    font = 0.85 * plt.rcParams["font.size"]
    box = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85)
    named = False
    for which, (axis, lim) in enumerate(zip(axes, (xlim, ylim))):
        if axis is None:
            continue
        for a, b in fr.zone_spans(axis, lim[0], lim[1], lab):
            span = ax.axvspan if which == 0 else ax.axhspan
            span(a, b, facecolor="none", edgecolor=HATCH, hatch="////", linewidth=0.0, zorder=3)
            if label and not named and b - a > 0.1:
                other = ylim if which == 0 else xlim
                pos = other[0] + 0.5 * (other[1] - other[0])
                x, y = (0.5 * (a + b), pos) if which == 0 else (pos, 0.5 * (a + b))
                ax.text(x, y, "damping zone", rotation=90 if which == 0 else 0, ha="center", va="center",
                        fontsize=font, bbox=box, zorder=4, clip_on=True)
                named = True


def stillness(fr: Frame, xlim, ylim) -> str:
    """Largest |omega_z| on the plane ahead of the head and behind the tail (for the caption)."""
    if not fr.has_body:
        return ""
    bx, by, sd = fr.body_layer()
    inside = np.argwhere(sd < 0.0)
    if inside.size == 0:
        return ""
    head, tail = bx[inside[:, 0].min()], bx[inside[:, 0].max()]
    wz, s = fr.get("wz"), fr.get("wz_start")
    x, y = fr.rel(s[0], wz.shape[0], 0.0, 0), fr.rel(s[1], wz.shape[1], 0.0, 1)
    (i0, i1), (j0, j1) = _crop(x, *xlim), _crop(y, *ylim)
    w, xs = np.abs(wz[i0:i1, j0:j1]) * fr.period, x[i0:i1]
    ahead, behind = w[xs < head - 0.1], w[xs > tail + 0.1]
    if ahead.size == 0 or behind.size == 0:
        return ""
    return ("; largest |omega_z %s| on this plane more than 0.1 %s ahead of the head (x/%s < %.2f): %.3g, behind the "
            "tail (x/%s > %.2f): %.3g" % (fr.tn, fr.ln, fr.ln, head - 0.1, ahead.max(), fr.ln, tail + 0.1,
                                          behind.max()))


def draw_plane(fr: Frame, ax, xlim, ylim, wlim: float):
    """omega_z at the cell corners (one pixel per corner, no interpolation) and the body outline."""
    wz, s = fr.get("wz"), fr.get("wz_start")
    x, y = fr.rel(s[0], wz.shape[0], 0.0, 0), fr.rel(s[1], wz.shape[1], 0.0, 1)
    (i0, i1), (j0, j1) = _crop(x, *xlim), _crop(y, *ylim)
    half = 0.5 * fr.h / fr.unit
    ax.imshow(wz[i0:i1, j0:j1].T * fr.period, origin="lower", cmap=CMAP, vmin=-wlim, vmax=wlim,
              interpolation="nearest", extent=[x[i0] - half, x[i1 - 1] + half, y[j0] - half, y[j1 - 1] + half])
    if fr.has_body:
        bx, by, sd = fr.body_layer()
        ax.contourf(bx, by, sd.T, levels=[-1e30, 0.0], colors=[BODY])
        ax.contour(bx, by, sd.T, levels=[0.0], colors="k", linewidths=plt.rcParams["lines.linewidth"])
    ax.set_xlim(x[i0] - half, x[i1 - 1] + half)
    ax.set_ylim(y[j0] - half, y[j1 - 1] + half)
    ax.set_aspect("equal")
    ax.set_xlabel("x / " + fr.ln)
    ax.set_ylabel("y / " + fr.ln)
    return (x[i0] - half, x[i1 - 1] + half), (y[j0] - half, y[j1 - 1] + half)


def fig_top(fr: Frame, path: str, args, width: float, height: float | None = None, dpi: int = DPI) -> str:
    view = fr.view()
    xlim = args.xlim or view[0]
    ylim = args.ylim or view[1]
    with plt.rc_context(style(width)):
        fig, ax, cax, _ = new_figure(width, (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]), height)
        lims = draw_plane(fr, ax, xlim, ylim, args.wlim)
        draw_zones(fr, ax, *lims)
        ax.set_title(fr.title())
        colour_bar(fig, cax, args.wlim, fr.wlabel())
        finish(fig, path, args, dpi)
    return ("top view in the frame that follows the body (origin at the body centre, head toward -x): omega_z T "
            "on the horizontal cell layer of the body centre, one pixel per cell corner, colour limits +-%g; "
            "body cross-section grey%s%s" % (args.wlim, ("; " + fr.zones_text()) if fr.zones_text() else "",
                                           stillness(fr, xlim, ylim)))


def box_plane(fr: Frame):
    """omega_z and the body's distance over the whole domain in the solver's coordinates."""
    dom = fr.meta["domain"]
    n, start, per = dom["cells"], dom["start"], dom["periodic"]
    wz, s = fr.get("wz"), fr.get("wz_start")
    full = np.full((n[0] + 1, n[1] + 1), np.nan, dtype=np.float32)
    idx = []
    for e in range(2):
        i = int(s[e]) - int(start[e]) + np.arange(wz.shape[e])
        idx.append(i % n[e] if per[e] else i)
    ok = [(i >= 0) & (i <= n[e]) for e, i in enumerate(idx)]
    full[np.ix_(idx[0][ok[0]], idx[1][ok[1]])] = wz[np.ix_(ok[0], ok[1])]
    if per[0]:
        full[n[0]] = full[0]
    if per[1]:
        full[:, n[1]] = full[:, 0]
    body = np.full((n[0], n[1]), 1.0e6, dtype=np.float32)
    if fr.has_body:
        sdf, ss = fr.get("sdf"), fr.get("sdf_start")
        k = min(max(int(fr.meta["k_mid"]) - int(ss[2]), 0), sdf.shape[2] - 1)
        idx = []
        for e in range(2):
            i = int(ss[e]) - int(start[e]) + np.arange(sdf.shape[e])
            idx.append(i % n[e] if per[e] else i)
        ok = [(i >= 0) & (i < n[e]) for e, i in enumerate(idx)]
        body[np.ix_(idx[0][ok[0]], idx[1][ok[1]])] = sdf[:, :, k][np.ix_(ok[0], ok[1])]
    x = [(int(start[e]) + np.arange(n[e] + 1)) * fr.h / fr.unit for e in range(2)]
    return x, full, body


def fig_box(fr: Frame, path: str, args, width: float, height: float | None = None, dpi: int = DPI) -> str:
    (x, y), full, body = box_plane(fr)
    half = 0.5 * fr.h / fr.unit
    with plt.rc_context(style(width)):
        fig, ax, cax, _ = new_figure(width, (y[-1] - y[0]) / (x[-1] - x[0]), height, lines=2)
        ax.imshow(full.T * fr.period, origin="lower", cmap=CMAP, vmin=-args.wlim, vmax=args.wlim,
                  interpolation="nearest", extent=[x[0] - half, x[-1] + half, y[0] - half, y[-1] + half])
        xb, yb = x[:-1] + half, y[:-1] + half
        if fr.has_body:
            ax.contourf(xb, yb, body.T, levels=[-1e30, 0.0], colors=[BODY])
            ax.contour(xb, yb, body.T, levels=[0.0], colors="k", linewidths=plt.rcParams["lines.linewidth"])
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        draw_zones(fr, ax, (x[0], x[-1]), (y[0], y[-1]), lab=True)
        ax.set_aspect("equal")
        ax.set_xlabel("x / " + fr.ln)
        ax.set_ylabel("y / " + fr.ln)
        ax.set_title(fr.title() + "\nwhole computational domain: " + fr.domain_text())
        colour_bar(fig, cax, args.wlim, fr.wlabel())
        finish(fig, path, args, dpi)
    return ("whole computational domain in the solver's coordinates (%s): omega_z T on the horizontal cell layer "
            "of the body centre, colour limits +-%g; body cross-section grey%s" % (
                fr.domain_text(), args.wlim, ("; " + fr.zones_text()) if fr.zones_text() else ""))


# --------------------------------------------------------------------------- cell-level zoom

def tail_tip(fr: Frame):
    """The rearmost point of the body on the plane (the place of the strongest vorticity without a body)."""
    if not fr.has_body:
        wz, s = fr.get("wz"), fr.get("wz_start")
        i, j = np.unravel_index(int(np.argmax(np.abs(wz))), wz.shape)
        return float(fr.rel(s[0], wz.shape[0], 0.0, 0)[i]) - 0.1, float(fr.rel(s[1], wz.shape[1], 0.0, 1)[j])
    bx, by, sd = fr.body_layer()
    inside = np.argwhere(sd < 0.0)
    if inside.size == 0:
        return 0.5, 0.0
    i, j = inside[np.argmax(inside[:, 0])]
    return float(bx[i]), float(by[j])


def fig_zoom(fr: Frame, path: str, args, width: float = BASE_WIDTH, dpi: int = DPI) -> str:
    """Cell-sized pixels of omega_z in a small region and two line cuts along the grid directions."""
    hl = fr.h / fr.unit
    if args.zoom:
        x0, x1, y0, y1 = args.zoom
    else:
        tx, ty = tail_tip(fr)
        x0, x1, y0, y1 = tx - 0.05, tx + 0.25, ty - 0.15, ty + 0.15
    wz, s = fr.get("wz"), fr.get("wz_start")
    x, y = fr.rel(s[0], wz.shape[0], 0.0, 0), fr.rel(s[1], wz.shape[1], 0.0, 1)
    (i0, i1), (j0, j1) = _crop(x, x0, x1), _crop(y, y0, y1)
    w = wz[i0:i1, j0:j1].astype(np.float64) * fr.period
    xs, ys = x[i0:i1], y[j0:j1]
    fluid = np.ones(w.shape, dtype=bool)
    if fr.has_body:
        bx, by, sd = fr.body_layer()
        # the body's distance at the corners of the region (nearest cell centre is enough for a mask)
        ci = np.clip(np.searchsorted(bx, xs), 0, bx.size - 1)
        cj = np.clip(np.searchsorted(by, ys), 0, by.size - 1)
        fluid = sd[np.ix_(ci, cj)] > 1.5 * fr.h
        far_x = (xs < bx[0]) | (xs > bx[-1])
        far_y = (ys < by[0]) | (ys > by[-1])
        fluid |= far_x[:, None] | far_y[None, :]
    # the strongest two-cell oscillation in the fluid: four consecutive values that zigzag (three
    # differences of alternating sign); its strength is the smallest of the three differences
    def zigzag(v):
        d = np.diff(v, axis=0)
        alt = (d[:-2] * d[1:-1] < 0.0) & (d[1:-1] * d[2:] < 0.0)
        out = np.zeros_like(v)
        out[1:-2] = np.where(alt, np.minimum(np.minimum(np.abs(d[:-2]), np.abs(d[1:-1])), np.abs(d[2:])), 0.0)
        return out

    zx, zy = zigzag(w), zigzag(w.T).T
    for zz in (zx, zy):
        zz[~fluid] = 0.0
        zz[:4] = zz[-4:] = 0.0
        zz[:, :4] = zz[:, -4:] = 0.0
    if args.cut:
        px, py = args.cut
        ic, jc = int(np.argmin(np.abs(xs - px))), int(np.argmin(np.abs(ys - py)))
    else:
        ic, jc = np.unravel_index(int(np.argmax(np.maximum(zx, zy))), w.shape)
    strength = (float(zx[ic, jc]), float(zy[ic, jc]), float(zx.max()), float(zy.max()))
    with plt.rc_context(style(width)):
        k = width / BASE_WIDTH
        aspect = (ys[-1] - ys[0] + hl) / (xs[-1] - xs[0] + hl)
        left, gap, right, top, bottom = 0.7 * k, 1.5 * k, 0.15 * k, 0.5 * k, 0.5 * k
        hl_text = "one square per cell corner, side h = %s / %g" % (fr.ln, fr.meta.get("res", 0))
        aw = 0.5 * (width - left - gap - right)
        ah = aw * aspect
        total = ah + top + bottom
        fig = plt.figure(figsize=(width, total))
        ax = fig.add_axes([left / width, bottom / total, aw / width, ah / total])
        cax = fig.add_axes([(left + aw + 0.1 * k) / width, bottom / total, 0.1 * k / width, ah / total])
        ax2 = fig.add_axes([(left + aw + gap) / width, bottom / total, aw / width, ah / total])
        xe = np.concatenate([xs - 0.5 * hl, [xs[-1] + 0.5 * hl]])
        ye = np.concatenate([ys - 0.5 * hl, [ys[-1] + 0.5 * hl]])
        lw = plt.rcParams["lines.linewidth"]
        ax.pcolormesh(xe, ye, w.T, cmap=CMAP, vmin=-args.wlim, vmax=args.wlim, edgecolors=(0.6, 0.6, 0.6),
                      linewidth=0.25 * lw, shading="flat")
        if fr.has_body:
            ax.contour(bx, by, sd.T, levels=[0.0], colors="k", linewidths=lw)
        ax.plot([xs[0], xs[-1]], [ys[jc], ys[jc]], color="k", linestyle=(0, (4, 3)))
        ax.plot([xs[ic], xs[ic]], [ys[0], ys[-1]], color="k", linestyle=(0, (1, 2)))
        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(ye[0], ye[-1])
        ax.set_aspect("equal")
        ax.set_xlabel("x / " + fr.ln)
        ax.set_ylabel("y / " + fr.ln)
        ax.set_title(fr.title() + "\n" + hl_text, loc="left")
        colour_bar(fig, cax, args.wlim, fr.wlabel())
        ms = 2.2 * k
        ax2.plot((xs - xs[ic]) / hl, w[:, jc], color="k", linestyle=(0, (4, 3)), marker="o", markersize=ms,
                 label="along x at y / L = %.4f" % ys[jc])
        ax2.plot((ys - ys[jc]) / hl, w[ic, :], color="k", linestyle=(0, (1, 2)), marker="s", markersize=ms,
                 markerfacecolor="w", label="along y at x / L = %.4f" % xs[ic])
        ax2.axhline(0.0, color=(0.6, 0.6, 0.6), linewidth=0.5 * lw)
        ax2.set_xlim(-20, 20)
        ax2.set_xlabel("distance from the crossing point / h")
        ax2.set_ylabel(fr.wlabel())
        ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=3.0,
                   borderaxespad=0.2, labelspacing=0.3)
        finish(fig, path, args, dpi)
    cutx, cuty = w[:, jc], w[ic, :]
    span = lambda v, c: v[max(0, c - 8):c + 9]
    flips = lambda v: int(np.count_nonzero(np.diff(np.sign(np.diff(v))) != 0))
    return ("cell-level zoom x/L in [%.3f, %.3f], y/L in [%.3f, %.3f] (body frame): omega_z T at the cell corners, "
            "one square per value, colour limits +-%g, body outline black; right: the values along the two lines, "
            "which cross at (%.4f, %.4f), %s; a zigzag is four consecutive values whose three differences alternate "
            "in sign, its strength the smallest of the three; strength at the crossing %.1f along x and %.1f along y "
            "(largest in the region, more than 1.5 h from the body: %.1f along x, %.1f along y); within 8 cells of "
            "the crossing the cut along x has %d slope reversals (range %.1f..%.1f), the cut along y %d "
            "(range %.1f..%.1f)"
            % (xs[0], xs[-1], ys[0], ys[-1], args.wlim, xs[ic], ys[jc],
               "a point given on the command line" if args.cut else "the strongest zigzag in the fluid",
               strength[0], strength[1], strength[2], strength[3], flips(span(cutx, ic)),
               span(cutx, ic).min(), span(cutx, ic).max(), flips(span(cuty, jc)), span(cuty, jc).min(),
               span(cuty, jc).max()))


# --------------------------------------------------------------------------- ray marching

def camera(az: float, el: float):
    """Screen right, screen up and viewing direction for azimuth and elevation in degrees (z is up)."""
    a, b = np.radians(az), np.radians(el)
    r = np.array([np.cos(a), np.sin(a), 0.0])
    d0 = np.array([-np.sin(a), np.cos(a), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    return r, np.sin(b) * d0 + np.cos(b) * ez, np.cos(b) * d0 - np.sin(b) * ez


_MARCH = {}


def marcher(nsteps: int):
    """First crossings of ``Q = iso`` (from below) and of the body surface along parallel rays."""
    if nsteps in _MARCH:
        return _MARCH[nsteps]
    import jax
    import jax.numpy as jnp

    if not _MARCH:
        print("  ray marching on %s" % (jax.devices(),), flush=True)
    big = 1.0e30

    def tri(vol, c):
        """Trilinear value at index coordinates ``c`` (N, 3) and whether the point is inside the array."""
        n = np.asarray(vol.shape, dtype=np.float32)
        ok = jnp.all((c >= 0.0) & (c <= n - 1.0), axis=1)
        cc = jnp.clip(c, 0.0, n - 1.0)
        i = jnp.clip(jnp.floor(cc).astype(jnp.int32), 0, np.asarray(vol.shape) - 2)
        f = cc - i
        i0, i1, i2 = i[:, 0], i[:, 1], i[:, 2]
        f0, f1, f2 = f[:, 0], f[:, 1], f[:, 2]
        g = lambda a, b, c_: vol[i0 + a, i1 + b, i2 + c_].astype(jnp.float32)
        c00 = g(0, 0, 0) * (1 - f0) + g(1, 0, 0) * f0
        c10 = g(0, 1, 0) * (1 - f0) + g(1, 1, 0) * f0
        c01 = g(0, 0, 1) * (1 - f0) + g(1, 0, 1) * f0
        c11 = g(0, 1, 1) * (1 - f0) + g(1, 1, 1) * f0
        return (c00 * (1 - f1) + c10 * f1) * (1 - f2) + (c01 * (1 - f1) + c11 * f1) * f2, ok

    def run(q, wz, sdf, qo, so, lo, hi, org, d, dt, iso, h):
        def fields(p):
            inside = jnp.all((p >= lo) & (p <= hi), axis=1)
            vq, okq = tri(q, (p - qo) / h)
            vs, oks = tri(sdf, (p - so) / h)
            return jnp.where(inside & okq, vq - iso, -big), jnp.where(inside & oks, -vs, -big)

        def body(carry, k):
            pq, ps, tq, ts = carry
            t = k * dt
            fq, fs = fields(org + t * d)
            hq = (pq < 0.0) & (fq >= 0.0) & jnp.isinf(tq)
            tq = jnp.where(hq, t - dt * fq / jnp.where(hq, fq - pq, 1.0), tq)
            hs = (ps < 0.0) & (fs >= 0.0) & jnp.isinf(ts)
            ts = jnp.where(hs, t - dt * fs / jnp.where(hs, fs - ps, 1.0), ts)
            return (fq, fs, tq, ts), None

        n = org.shape[0]
        init = (jnp.full(n, -big), jnp.full(n, -big), jnp.full(n, jnp.inf), jnp.full(n, jnp.inf))
        (_, _, tq, ts), _ = jax.lax.scan(body, init, jnp.arange(nsteps, dtype=jnp.float32))

        def grad(vol, o, p):
            cols = []
            for e in range(3):
                step = jnp.zeros(3).at[e].set(h)
                cols.append(tri(vol, (p + step - o) / h)[0] - tri(vol, (p - step - o) / h)[0])
            return jnp.stack(cols, axis=1)

        pq = org + jnp.where(jnp.isinf(tq), 0.0, tq)[:, None] * d
        ps = org + jnp.where(jnp.isinf(ts), 0.0, ts)[:, None] * d
        return tq, ts, grad(q, qo, pq), grad(sdf, so, ps), tri(wz, (pq - qo) / h)[0]

    _MARCH[nsteps] = jax.jit(run)
    return _MARCH[nsteps]


def ray_image(fr: Frame, bounds, az: float, el: float, pixels: int, iso: float, wlim: float, colour: bool,
              step_cells: float = 0.5):
    """RGB image (rows from the top) of the first surface along each ray, and its screen extent."""
    import jax.numpy as jnp

    r, u, d = camera(az, el)
    lo, hi = np.asarray([b[0] for b in bounds]), np.asarray([b[1] for b in bounds])
    corners = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1)
                        for k in (0, 1)])
    a, b, c = corners @ r, corners @ u, corners @ d
    px = (a.max() - a.min()) / pixels
    rows = int(np.ceil((b.max() - b.min()) / px))
    aa = a.min() + (np.arange(pixels) + 0.5) * px
    bb = b.max() - (np.arange(rows) + 0.5) * px
    ga, gb = np.meshgrid(aa, bb)
    org = ga.reshape(-1, 1) * r + gb.reshape(-1, 1) * u + c.min() * d
    hl = fr.h / fr.unit
    dt = step_cells * hl
    nsteps = int(np.ceil((c.max() - c.min()) / dt)) + 1
    q, qs = fr.get("q"), fr.get("q_start")
    if fr.has_body:
        sdf, ss = fr.get("sdf"), fr.get("sdf_start")
    else:                                    # no body: a distance that is positive everywhere
        sdf, ss = np.full((2, 2, 2), 1.0e6, dtype=np.float32), qs
    wz = fr.get("wzc") if (colour and "wzc" in fr.z.files) else None
    qo = np.array([fr.rel(qs[e], 1, 0.5, e)[0] for e in range(3)])
    so = np.array([fr.rel(ss[e], 1, 0.5, e)[0] for e in range(3)])
    scale_q, scale_w = fr.period ** 2, fr.period
    f32 = lambda v: jnp.asarray(np.asarray(v, dtype=np.float32))
    out = marcher(nsteps)(jnp.asarray(q), jnp.asarray(q if wz is None else wz), f32(sdf / fr.unit), f32(qo),
                          f32(so), f32(lo), f32(hi), f32(org), f32(d), np.float32(dt), np.float32(iso / scale_q),
                          np.float32(hl))
    tq, ts, gq, gs, wv = (np.asarray(v) for v in out)
    hit_q = np.isfinite(tq) & (tq <= ts)
    hit_s = np.isfinite(ts) & (ts < tq)
    light = -d + 0.6 * u - 0.4 * r
    light /= np.linalg.norm(light)

    def shade(g, sign):
        n = sign * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
        return AMBIENT + (1.0 - AMBIENT) * np.clip(n @ light, 0.0, 1.0)

    rgb = np.tile(np.asarray(GROUND, dtype=np.float32), (org.shape[0], 1))
    if wz is None:
        base = np.tile(np.asarray(PLAIN, dtype=np.float32), (org.shape[0], 1))
    else:
        base = plt.get_cmap(CMAP)(Normalize(-wlim, wlim)(wv * scale_w))[:, :3].astype(np.float32)
    rgb[hit_q] = (base * shade(gq, -1.0)[:, None])[hit_q]
    rgb[hit_s] = (np.asarray(BODY_3D, dtype=np.float32) * (0.6 + 1.4 * shade(gs, 1.0)[:, None]))[hit_s]
    alpha = (hit_q | hit_s).astype(np.float32)[:, None]
    image = np.concatenate([rgb, alpha], axis=1).reshape(rows, pixels, 4)
    extent = [a.min(), a.max(), b.max() - rows * px, b.max()]
    stats = {"pixels_iso": int(hit_q.sum()), "pixels_body": int(hit_s.sum()), "steps": nsteps}
    return image, extent, (r, u, d), (lo, hi), stats


def _ticks(lo: float, hi: float, step: float):
    first = np.ceil(lo / step - 1e-9) * step
    return np.arange(first, hi + 1e-9, step)


def draw_box_axes(ax, cam, lo, hi, k: float, unit: str = "L"):
    """The nine edges of the three back faces of the view box, with ticks on three silhouette edges."""
    r, u, d = cam
    proj = lambda p: (np.asarray(p) @ r, np.asarray(p) @ u)
    near = [lo[e] if d[e] > 0 else hi[e] for e in range(3)]
    far = [hi[e] if d[e] > 0 else lo[e] for e in range(3)]
    lw = plt.rcParams["lines.linewidth"]
    grey = (0.35, 0.35, 0.35)
    for e in range(3):
        o1, o2 = [x for x in range(3) if x != e]
        for v1 in (lo[o1], hi[o1]):
            for v2 in (lo[o2], hi[o2]):
                if v1 == near[o1] and v2 == near[o2]:
                    continue
                p0, p1 = [0.0] * 3, [0.0] * 3
                p0[e], p1[e] = lo[e], hi[e]
                p0[o1] = p1[o1] = v1
                p0[o2] = p1[o2] = v2
                (a0, b0), (a1, b1) = proj(p0), proj(p1)
                ax.plot([a0, a1], [b0, b1], color=grey, linewidth=lw, zorder=1, solid_capstyle="round")
    font = plt.rcParams["font.size"]
    fig = ax.figure
    x0, x1 = ax.get_xlim()
    em = font / 72.0 * (x1 - x0) / (ax.get_position().width * fig.get_figwidth())    # one font size in data units
    centre = np.array(proj(0.5 * (np.asarray(lo) + np.asarray(hi))))
    # x along the front bottom edge, y along the bottom edge on the near x side, z on the front edge at far x
    edges = {0: {1: near[1], 2: far[2]}, 1: {0: near[0], 2: far[2]}, 2: {0: far[0], 1: near[1]}}
    names = tuple(a + " / " + unit for a in "xyz")

    def point(e, v):
        p = [0.0] * 3
        p[e] = v
        for key, val in edges[e].items():
            p[key] = val
        return np.array(proj(p))

    for e in range(3):
        a, b = point(e, lo[e]), point(e, hi[e])
        along = (b - a) / np.linalg.norm(b - a)
        od = np.array([along[1], -along[0]])               # the normal of the edge on the screen, outward
        if od @ (0.5 * (a + b) - centre) < 0.0:
            od = -od
        flat = abs(od[1]) > 0.5
        ha = "center" if abs(od[0]) < 0.35 else ("left" if od[0] > 0 else "right")
        va = "center" if abs(od[1]) < 0.35 else ("bottom" if od[1] > 0 else "top")
        step = 0.5 if hi[e] - lo[e] > 1.2 else 0.25
        for v in _ticks(lo[e], hi[e], step):
            if e == 0 and abs(v - near[0]) < 1e-9:      # the corner shared with the y edge keeps the y label only
                continue
            q = point(e, v)
            ax.plot([q[0], q[0] + 0.3 * em * od[0]], [q[1], q[1] + 0.3 * em * od[1]], color=grey, linewidth=lw,
                    zorder=1)
            ax.text(q[0] + 0.6 * em * od[0], q[1] + 0.6 * em * od[1], "%g" % (0.0 if abs(v) < 1e-9 else v),
                    ha=ha, va=va, fontsize=font)
        q = point(e, 0.5 * (lo[e] + hi[e])) + (2.6 if flat else 4.4) * em * od
        ax.text(q[0], q[1], names[e], ha="center", va="center", fontsize=font)


def fig_iso(fr: Frame, path: str, args, width: float, height: float | None = None, dpi: int = DPI,
            side: bool = False, pixels: int = 1600) -> str:
    view = fr.view()
    # the oblique view of a swimmer is cut to a slab about its plane unless the frame or the command says otherwise
    slab = (max(view[2][0], -0.3), min(view[2][1], 0.3)) if "gait" in fr.meta else view[2]
    view3 = [tuple(v) for v in fr.meta["view3d"]] if "view3d" in fr.meta else [view[0], view[1], slab]
    zlim = args.zlim or (view[2] if side else view3[2])
    bounds = [args.xlim or view[0], args.ylim or view[1], zlim]
    # never beyond the stored volume
    q, qs = fr.get("q"), fr.get("q_start")
    for e in range(3):
        c = fr.rel(qs[e], q.shape[e], 0.5, e)
        bounds[e] = (max(bounds[e][0], c[0]), min(bounds[e][1], c[-1]))
    az, el = (0.0, 0.0) if side else args.camera
    t0 = time.perf_counter()
    image, extent, cam, (lo, hi), stats = ray_image(fr, bounds, az, el, pixels, args.iso, args.wlim, args.colour,
                                                    args.step)
    seconds = time.perf_counter() - t0
    coloured = args.colour and "wzc" in fr.z.files
    with plt.rc_context(style(width)):
        em = BASE_FONT / 72.0 * (extent[1] - extent[0]) / (0.8 * BASE_WIDTH)  # about one font size in data units
        pad = (0.0, 0.0, 0.0, 0.0) if side else (4.5 * em, 6.0 * em, 3.6 * em, 0.5 * em)   # left, right, bottom, top
        ext = [extent[0] - pad[0], extent[1] + pad[1], extent[2] - pad[2], extent[3] + pad[3]]
        fig, ax, cax, k = new_figure(width, (ext[3] - ext[2]) / (ext[1] - ext[0]), height, bar=coloured, frame=side,
                                     lines=2)
        ax.set_facecolor(GROUND)
        ax.imshow(image, extent=extent, interpolation="nearest", zorder=5)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        if side:
            ax.set_xlabel("x / " + fr.ln)
            ax.set_ylabel("z / " + fr.ln)
            draw_zones(fr, ax, (lo[0], hi[0]), (lo[2], hi[2]), axes=(0, None))
        else:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            draw_box_axes(ax, cam, lo, hi, k, fr.ln)
            r3, u3, _ = cam
            named = False
            for axis in (0, 1):                 # the zones as hatched patches on the floor of the box
                other = 1 - axis
                for a, b in fr.zone_spans(axis, lo[axis], hi[axis]):
                    corners = []
                    for va, vo in ((a, lo[other]), (b, lo[other]), (b, hi[other]), (a, hi[other])):
                        pt = [0.0, 0.0, lo[2]]
                        pt[axis], pt[other] = va, vo
                        corners.append((np.dot(pt, r3), np.dot(pt, u3)))
                    xs, ys = zip(*corners)
                    ax.fill(xs, ys, facecolor="none", edgecolor=HATCH, hatch="////", linewidth=0.0, zorder=1)
                    if not named and b - a > 0.1:
                        ax.text(sum(xs) / 4.0, sum(ys) / 4.0, "damping zone", ha="center", va="center", zorder=2,
                                fontsize=0.85 * plt.rcParams["font.size"],
                                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))
                        named = True
        what = r"iso-surface $Q\,%s^2$ = %g" % (fr.tn, args.iso) + (
            " coloured by " + fr.wlabel() if coloured else "")
        ax.set_title(fr.title() + "\n" + what + (", body dark grey" if fr.has_body else "")
                     + (", seen along y" if side else ""))
        if coloured:
            colour_bar(fig, cax, args.wlim, fr.wlabel() + " on the iso-surface")
        finish(fig, path, args, dpi)
    print("  ray image %s: %d steps, %.1f s, iso pixels %d, body pixels %d" % (
        os.path.basename(path), stats["steps"], seconds, stats["pixels_iso"], stats["pixels_body"]), flush=True)
    return ("%s: iso-surface Q T^2 = %g (Q criterion at the cell centres, trilinear sampling, no smoothing)%s and the "
            "body surface (signed distance 0, dark grey), first hit along parallel rays (step %g h), Lambert shading; "
            "%s; x/L in [%.2f, %.2f], y/L in [%.2f, %.2f], z/L in [%.2f, %.2f] about the body centre%s"
            % ("side view along +y" if side else "oblique view (azimuth %g, elevation %g degrees)" % (az, el),
               args.iso, ", coloured by omega_z T at the surface with limits +-%g" % args.wlim if coloured else "",
               args.step, "orthographic", lo[0], hi[0], lo[1], hi[1], lo[2], hi[2],
               ("; " + fr.zones_text() + (" on the floor of the box" if not side else "")) if fr.zones_text() else ""))


# --------------------------------------------------------------------------- stills and movies

KINDS = {"top": fig_top, "box": fig_box, "iso": fig_iso, "side": lambda fr, p, a, w, **kw: fig_iso(fr, p, a, w, side=True, **kw),
         "zoom": lambda fr, p, a, w, **kw: fig_zoom(fr, p, a, w, dpi=kw.get("dpi", DPI))}


def find_ffmpeg(args):
    for cand in (args.ffmpeg, os.environ.get("FLUIDCRAFT_FFMPEG"), shutil.which("ffmpeg"),
                 os.path.expanduser("~/.local/bin/ffmpeg")):
        if cand and os.path.exists(cand):
            return cand
    return None


_SELF = []


def self_commit() -> str:
    """The commit of this script's checkout (empty when it is not in a git tree)."""
    if not _SELF:
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            done = subprocess.run(["git", "-C", here, "rev-parse", "--short=7", "HEAD"], capture_output=True,
                                  text=True, timeout=20)
            _SELF.append(done.stdout.strip() if done.returncode == 0 else "")
        except (OSError, subprocess.SubprocessError):
            _SELF.append("")
    return _SELF[0]


def caption_line(name: str, fr: Frame, what: str) -> str:
    m = fr.meta
    grid = "L/h = %g, %s cells" % (m.get("res", 0), " x ".join(str(n) for n in m.get("cells", [])))
    note = ""
    if NOTE:
        note += " " + NOTE + "."
    drawn = (", drawn by render_swim.py at " + self_commit()) if self_commit() else ""
    case = "3D self-propelled eel, gait %s%s" % (m.get("gait", "?"), (", " + fr.reynolds()) if fr.reynolds() else "")
    return "%s: %s. Case %s, %s, %s, t = %.2f T.%s Source: %s%s." % (
        name, what, case, fr.domain_text(), grid, fr.t, note, fr.source(), drawn)


def movie(files, kind: str, base: str, out: str, args, captions: list) -> None:
    width, height, dpi = args.width / 100.0, args.height / 100.0, 100
    tmp = os.path.join(out, "movies", f"_{base}_{kind}")
    os.makedirs(tmp, exist_ok=True)
    t0 = time.perf_counter()
    what = ""
    for n, f in enumerate(files):
        fr = Frame(f)
        png = os.path.join(tmp, f"f_{n:05d}.png")
        if kind == "iso":
            what = fig_iso(fr, png, args, width, height, dpi, pixels=int(0.8 * args.width))
        else:
            what = KINDS[kind](fr, png, args, width, height=height, dpi=dpi)
        if args.deadline and time.time() > args.deadline:
            print(f"  {kind}: time budget reached at frame {n}", flush=True)
            break
    first, last = Frame(files[0]), Frame(files[n])
    mp4 = os.path.join(out, "movies", f"{base}_{kind}.mp4")
    ff = find_ffmpeg(args)
    cmd = [ff or "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i",
           os.path.join(tmp, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
           "-movflags", "+faststart", mp4]
    if ff is None:
        print("  no ffmpeg here; frames kept in %s; encode with: %s" % (tmp, " ".join(cmd)), flush=True)
        return
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        print("  ffmpeg failed: %s" % done.stderr[-500:], flush=True)
        return
    if not args.keep_png:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  %s: %d frames, %.1f s" % (mp4, n + 1, time.perf_counter() - t0), flush=True)
    captions.append(caption_line(os.path.basename(mp4), last,
                                 "movie, %d frames at %g frames per second, t = %.2f T to the time given, %dx%d H.264; "
                                 "each frame: %s" % (n + 1, args.fps, first.t, args.width, args.height, what)))


def pair(text: str):
    a, b = text.split(":")
    return float(a), float(b)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("path")
    p.add_argument("--out", default=None, help="folder of figures/ and movies/ (default: the run folder)")
    p.add_argument("--kinds", default="top,box,iso,side,zoom", help="stills to make")
    p.add_argument("--movies", default="top,box,iso", help="movies to make ('none' for none)")
    p.add_argument("--stills", default="last", help="'last', 'all' or frame numbers (positions in the set), comma separated")
    p.add_argument("--wlim", type=float, default=WLIM)
    p.add_argument("--iso", type=float, default=ISO)
    p.add_argument("--camera", default="-25,30", help="azimuth,elevation of the oblique view in degrees")
    p.add_argument("--plain", dest="colour", action="store_false", help="one colour for the iso-surface")
    p.add_argument("--step", type=float, default=0.5, help="ray step in cells")
    p.add_argument("--xlim", type=pair, default=None)
    p.add_argument("--ylim", type=pair, default=None)
    p.add_argument("--zlim", type=pair, default=None)
    p.add_argument("--zoom", default=None, help="x0:x1,y0:y1 of the cell-level zoom (default: around the tail tip)")
    p.add_argument("--cut", default=None, help="x,y of the crossing point of the two line cuts")
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--ffmpeg", default=None)
    p.add_argument("--keep-png", action="store_true")
    p.add_argument("--budget", type=float, default=None, help="seconds after which movies stop adding frames")
    p.add_argument("--suffix", default="", help="appended to the file names")
    p.add_argument("--centre", default=None, help="a stored field as PATH: the point x,y,z the pictures follow "
                   "(default: the centroid of the body, or the middle of the domain)")
    p.add_argument("--view", default=None, help="a stored field as PATH: the window x0:x1,y0:y1,z0:z1 about the centre")
    p.add_argument("--periodic", default="1,1,1", help="a stored field as PATH: which directions are periodic")
    p.add_argument("--unit", type=float, default=1.0, help="a stored field as PATH: the length the axes are scaled by")
    p.add_argument("--tunit", type=float, default=1.0, help="a stored field as PATH: the time unit of rates and times")
    p.add_argument("--title", default=None, help="a stored field as PATH: the name of the case in the titles")
    p.add_argument("--unit-name", default="L", help="a stored field as PATH: the symbol of the length unit (L, D, ...)")
    p.add_argument("--tunit-name", default="T", help="a stored field as PATH: the symbol of the time unit")
    p.add_argument("--nu", type=float, default=None, help="a stored field as PATH: viscosity, for Re = unit^2/(nu tunit)")
    p.add_argument("--dpi", type=int, default=DPI, help="resolution of the stills (7.09 inches wide)")
    p.add_argument("--note", default="", help="a remark written on every picture and into every caption")
    args = p.parse_args(argv)
    args.camera = tuple(float(v) for v in args.camera.split(","))
    if args.zoom:
        (x0, x1), (y0, y1) = (pair(v) for v in args.zoom.split(","))
        args.zoom = (x0, x1, y0, y1)
    if args.cut:
        args.cut = tuple(float(v) for v in args.cut.split(","))
    args.deadline = None if args.budget is None else time.time() + args.budget
    global NOTE
    NOTE = args.note
    root = args.path if os.path.isdir(args.path) else os.path.dirname(os.path.abspath(args.path))
    out = args.out or root
    if os.path.isfile(args.path) and "wz" not in np.load(args.path).files:      # a velocity field, not a frame
        args.path = field_to_frame(args.path, out, args)
    sets = find_sets(args.path)
    if not sets:
        print("no frame files under " + args.path)
        return 1
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    captions = []
    kinds = [k for k in args.kinds.split(",") if k and k != "none"]
    movies = [k for k in args.movies.split(",") if k and k != "none"]
    for name, files in sets.items():
        print("%s: %d frames" % (name, len(files)), flush=True)
        if args.stills == "last":
            chosen = [files[-1]]
        elif args.stills == "all":
            chosen = files
        else:
            chosen = [files[int(v)] for v in args.stills.split(",")]
        for f in chosen:
            fr = Frame(f)
            for kind in kinds:
                png = "%s_t%05.2f_%s%s.png" % (name, fr.t, kind, args.suffix)
                try:
                    what = KINDS[kind](fr, os.path.join(out, "figures", png), args, BASE_WIDTH, dpi=args.dpi)
                except Exception as err:                      # one failed picture must not stop the others
                    print("  %s failed: %r" % (png, err), flush=True)
                    continue
                captions.append(caption_line(png, fr, what))
                print("  " + png, flush=True)
        if len(files) > 1 and movies:
            os.makedirs(os.path.join(out, "movies"), exist_ok=True)
            for kind in movies:
                try:
                    movie(files, kind, name + args.suffix, out, args, captions)
                except Exception as err:
                    print("  movie %s failed: %r" % (kind, err), flush=True)
    with open(os.path.join(out, "figures", "captions.txt"), "a") as fh:
        for line in captions:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
