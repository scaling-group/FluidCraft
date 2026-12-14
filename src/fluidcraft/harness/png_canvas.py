"""A small raster canvas for the setup previews: filled masks, lines and arrows, written as PNG with the standard
library (zlib, struct). NumPy only; no plotting library."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

WHITE, BLACK, LIGHT = (255, 255, 255), (30, 39, 51), (225, 230, 236)
BLUE, RED = (58, 120, 194), (179, 38, 30)


class Canvas:
    def __init__(self, width: int, height: int, bg=WHITE):
        self.a = np.zeros((height, width, 3), dtype=np.uint8)
        self.a[:] = bg

    def rect(self, x0, y0, x1, y1, color, width: int = 1):
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        for k in range(width):
            self.line(x0 + k, y0 + k, x1 - k, y0 + k, color)
            self.line(x0 + k, y1 - k, x1 - k, y1 - k, color)
            self.line(x0 + k, y0 + k, x0 + k, y1 - k, color)
            self.line(x1 - k, y0 + k, x1 - k, y1 - k, color)

    def line(self, x0, y0, x1, y1, color, width: int = 1):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        xs = np.rint(np.linspace(x0, x1, n)).astype(int)
        ys = np.rint(np.linspace(y0, y1, n)).astype(int)
        h, w = self.a.shape[:2]
        for dx in range(-(width // 2), width - width // 2):
            for dy in range(-(width // 2), width - width // 2):
                xx, yy = xs + dx, ys + dy
                ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                self.a[yy[ok], xx[ok]] = color

    def arrow(self, x0, y0, x1, y1, color, width: int = 2, head: float = 7.0):
        self.line(x0, y0, x1, y1, color, width)
        ang = np.arctan2(y1 - y0, x1 - x0)
        for s in (+1, -1):
            a = ang + np.pi + s * 0.45
            self.line(x1, y1, x1 + head * np.cos(a), y1 + head * np.sin(a), color, width)

    def blit_mask(self, x0: int, y0: int, mask: np.ndarray, color):
        """Paint ``mask`` (rows top to bottom) at (x0, y0)."""
        h, w = mask.shape
        self.a[y0:y0 + h, x0:x0 + w][mask] = color

    def save(self, path) -> Path:
        path = Path(path)
        path.write_bytes(png_bytes(self.a))
        return path


def png_bytes(rgb: np.ndarray) -> bytes:
    """An 8-bit RGB PNG of ``rgb`` (rows top to bottom)."""
    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + np.ascontiguousarray(rgb[r]).tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
