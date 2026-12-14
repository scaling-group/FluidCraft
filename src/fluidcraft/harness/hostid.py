"""A machine identity for certificates that does not reveal the machine's name.

``host_id()`` is the HMAC-SHA256 of the machine name keyed by a random salt kept in ``~/.fluidcraft/host_salt``
(32 random bytes, created on first use, readable by the user only), cut to 12 hex characters. Two certificates
written on one machine carry the same identity; nobody without the salt can test a guessed name against it. A
machine whose salt file cannot be written gets a fresh salt per process (the identity then changes between runs).
Standard library only.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import platform
import secrets
from pathlib import Path

SALT_FILE = Path.home() / ".fluidcraft" / "host_salt"
_SALT: bytes | None = None


def _salt() -> bytes:
    global _SALT
    if _SALT is not None:
        return _SALT
    try:
        data = SALT_FILE.read_bytes()
        if len(data) >= 16:
            _SALT = data
            return _SALT
    except OSError:
        pass
    data = secrets.token_bytes(32)
    try:
        SALT_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(SALT_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except FileExistsError:                      # another process created it first: use that one
        try:
            data = SALT_FILE.read_bytes() or data
        except OSError:
            pass
    except OSError:
        pass
    _SALT = data
    return _SALT


def host_id(name: str | None = None) -> str:
    """The salted identity of the machine ``name`` (default: this machine's name)."""
    node = platform.node() if name is None else str(name)
    return hmac.new(_salt(), node.encode(), hashlib.sha256).hexdigest()[:12]
