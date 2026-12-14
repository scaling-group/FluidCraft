"""Nonces and seeds of the held-out draws (standard library only, so that the gate pipeline needs no NumPy)."""

from __future__ import annotations

import hashlib
import secrets


def new_nonce() -> int:
    """A fresh 63-bit nonce."""
    return secrets.randbits(63)


def derive_seed(nonce: int, label: str) -> int:
    """A 64-bit seed for the draw ``label`` under ``nonce`` (independent streams for different labels)."""
    digest = hashlib.sha256(f"fluidcraft-heldout/1:{int(nonce)}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "little")
