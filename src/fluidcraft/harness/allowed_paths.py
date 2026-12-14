"""Allowed paths of each harness level and the path check of ``fluidcraft gate`` (docs/harness.md, "gate").

The table is ``gates/levels.json`` (schema ``fluidcraft-gate-levels/1``), a public, versioned file of the judge:

* ``protected``: the judge's paths (gates, thresholds, catalogue, reference data, the existing tests, the shape
  library). A candidate may never modify or delete a file under them; ``judge_tree_sha256`` is a hash over them.
  A glob that starts with ``!`` takes a path out of the protected set (it is then guarded by its allow rule's
  content check instead).
* ``never``: paths no level may add or change (test hooks, import hooks, packaging, git metadata, hidden files,
  compiled code). Matched without regard to case, since a case-insensitive file system would map
  ``SRC/Fluidcraft/...`` onto the protected file.
* ``levels``: per level the allow rules ``{"glob", "changes": ["A", "M"], "python": profile, "check": name}``
  and ``inherits`` (a level includes every rule of the level it inherits).

A change passes when its path is well formed, matches no ``never`` glob, is not a modification of a protected
file, and matches an allow rule of the level that permits that kind of change (``A`` add, ``M`` modify). Deleting
a file, a symbolic link, a submodule, an executable mode, a binary patch or a file larger than ``max_bytes`` fails
at every level.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


@lru_cache(maxsize=None)
def _regex(glob: str, fold: bool) -> re.Pattern:
    out, i = [], 0
    while i < len(glob):
        c = glob[i]
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("".join(out) + r"\Z", re.IGNORECASE if fold else 0)


def match(glob: str, path: str, fold: bool = False) -> bool:
    """Whether ``path`` (forward slashes, relative to the repository root) matches ``glob``: ``*`` and ``?`` stay
    inside one path component, ``**`` matches any number of components. ``fold`` ignores case."""
    return _regex(glob, fold).match(path) is not None


def globs(when) -> list[str]:
    """The globs of a gate's ``when``: one glob or a list of globs."""
    return [when] if isinstance(when, str) else list(when or [])


def match_any(when, path: str) -> bool:
    """Whether ``path`` matches the glob ``when`` or one of the globs of a list ``when``."""
    return any(match(g, path) for g in globs(when))


def protected(path: str, table: dict) -> bool:
    """Whether ``path`` is a protected (judge) path: the last matching glob of ``protected`` decides, ``!glob``
    excludes. Case is ignored."""
    hit = False
    for g in table["protected"]:
        if g.startswith("!"):
            if match(g[1:], path, fold=True):
                hit = False
        elif match(g, path, fold=True):
            hit = True
    return hit


def malformed(path: str) -> str | None:
    """Why ``path`` is not a plain repository path, or ``None``."""
    if not path or not path.isascii() or not path.isprintable():
        return "not a printable ASCII path"
    if "\\" in path or ":" in path or path.startswith("/"):
        return "backslash, colon or absolute path"
    for part in path.split("/"):
        if part in ("", ".", ".."):
            return "empty, '.' or '..' component"
        if part != part.rstrip(". "):
            return "a component ends in a dot or a space (Windows drops them)"
        if part.split(".")[0].lower() in WINDOWS_RESERVED:
            return f"reserved device name {part!r}"
        if any(c in part for c in '<>"|?*'):
            return "a character that Windows does not allow"
    return None


def rules(level: int, table: dict) -> list[dict]:
    """The allow rules of ``level`` with those of every level it inherits."""
    out, seen, n = [], set(), str(level)
    while n is not None and n not in seen:
        seen.add(n)
        lv = table["levels"][n]
        out = list(lv.get("allow", [])) + out
        n = lv.get("inherits")
        n = None if n is None else str(n)
    return out


@dataclass
class PathVerdict:
    path: str
    change: str
    ok: bool
    reason: str
    rule: dict | None = None


def check_change(path: str, change: str, level: int, table: dict, *, old_mode: str = "100644",
                 new_mode: str = "100644", binary: bool = False, size: int = 0) -> PathVerdict:
    """The path verdict of one changed file (``change``: ``A`` added, ``M`` modified, ``D`` deleted, ``T`` type
    changed)."""
    def no(reason):
        return PathVerdict(path, change, False, reason)

    why = malformed(path)
    if why:
        return no(f"malformed path: {why}")
    for g in table.get("never", []):
        if match(g, path, fold=True):
            return no(f"never allowed at any level ({g})")
    if change == "D":
        return no("deletes a file (no level deletes files)")
    if change not in ("A", "M"):
        return no(f"change of type {change!r} (only additions and modifications are allowed)")
    if new_mode not in table.get("modes", ["100644"]):
        return no(f"file mode {new_mode} (only regular files {table.get('modes', ['100644'])})")
    if change == "M" and new_mode != old_mode:
        return no(f"changes the file mode {old_mode} -> {new_mode}")
    if binary:
        return no("binary content")
    limit = int(table.get("max_bytes", 1_000_000))
    if size > limit:
        return no(f"{size} bytes, above the limit of {limit}")
    if change == "M" and protected(path, table):
        return no("modifies a protected (judge) path")
    for rule in rules(level, table):
        if match(rule["glob"], path):
            if change in rule.get("changes", ["A", "M"]):
                if protected(path, table) and not rule.get("protected_add", False):
                    return no("adds a file under a protected (judge) path")
                return PathVerdict(path, change, True, f"level {level}: {rule['glob']}", rule)
    kinds = {"A": "adding", "M": "modifying"}[change]
    return no(f"{kinds} this path is outside the allowed paths of level {level}")


def rule_for(path: str, change: str, level: int, table: dict) -> dict | None:
    for rule in rules(level, table):
        if match(rule["glob"], path) and change in rule.get("changes", ["A", "M"]):
            return rule
    return None
