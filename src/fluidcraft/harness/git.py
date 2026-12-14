"""Git plumbing of ``fluidcraft gate``: the judge commit, the candidate patch, the protected-tree hash and the
temporary checkout (docs/harness.md, "gate"). Standard library and the ``git`` program only.

Everything is computed from git objects, never from files on disk, so line-ending settings, filters and the
user's diff configuration cannot change a hash: the patch is ``git diff --binary --full-index --no-renames`` with
fixed options, applied to a temporary index of the judge tree (``git apply --cached``, which runs no filter or
hook), and the applied tree is a git tree object.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .allowed_paths import protected

GIT_CONFIG = ("-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-c", "core.quotepath=off",
              "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "-c", "diff.relative=false",
              "-c", "diff.suppressBlankEmpty=false", "-c", "apply.whitespace=nowarn",
              # no repository hook runs during the gate: the hooks folder is one that does not exist
              "-c", "core.hooksPath=" + str(Path(tempfile.gettempdir()) / "fluidcraft-gate-no-hooks"))
DIFF = ("diff", "--binary", "--full-index", "--no-renames", "--no-color", "--no-ext-diff", "--no-textconv",
        "--src-prefix=a/", "--dst-prefix=b/", "--diff-algorithm=myers", "--indent-heuristic",
        "--ignore-submodules=none", "--no-relative")
IDENTITY = {"GIT_AUTHOR_NAME": "fluidcraft gate", "GIT_AUTHOR_EMAIL": "fluidcraft-gate",
            "GIT_COMMITTER_NAME": "fluidcraft gate", "GIT_COMMITTER_EMAIL": "fluidcraft-gate",
            "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z"}


class GateError(RuntimeError):
    """A git step of the gate failed (not a verdict on the candidate)."""


def _env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.update(extra or {})
    return env


def git(repo, *args, input: bytes | None = None, env: dict | None = None, check: bool = True) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), *GIT_CONFIG, *args], input=input, capture_output=True,
                       env=_env(env))
    if check and r.returncode != 0:
        raise GateError(f"git {' '.join(args[:2])}: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def toplevel(path) -> Path:
    return Path(git(path, "rev-parse", "--show-toplevel").decode().strip())


def commit_of(repo, rev: str) -> str:
    return git(repo, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}").decode().strip()


def merge_base(repo, a: str, b: str) -> str:
    return git(repo, "merge-base", a, b).decode().strip()


def worktree_tree(repo) -> str:
    """The tree of the working tree (committed, staged, unstaged and untracked files that git does not ignore),
    built in a temporary index; the user's index is not touched."""
    with tempfile.TemporaryDirectory(prefix="fluidcraft-gate-index-") as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git(repo, "read-tree", "HEAD", env=env)
        git(repo, "add", "-A", "--", ".", env=env)
        return git(repo, "write-tree", env=env).decode().strip()


@dataclass
class Candidate:
    kind: str            # "commit", "worktree" or "patch"
    ref: str             # what the user named
    base: str | None     # the commit the patch was taken from (None for a patch file)
    patch: bytes
    tip: str | None = None   # the candidate's commit (the named commit, or HEAD of the working tree; None: patch)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.patch).hexdigest()


def candidate(repo, judge: str, ref: str | None) -> Candidate:
    """The candidate as a patch: a patch file, a commit or branch (diff from its merge base with the judge), or
    the working tree when ``ref`` is ``None``."""
    if ref is not None and Path(ref).is_file():
        return Candidate("patch", ref, None, Path(ref).read_bytes())
    if ref is None:
        head = commit_of(repo, "HEAD")
        base = merge_base(repo, judge, head)
        return Candidate("worktree", "working tree", base, git(repo, *DIFF, base, worktree_tree(repo)), head)
    tip = commit_of(repo, ref)
    base = merge_base(repo, judge, tip)
    return Candidate("commit", ref, base, git(repo, *DIFF, base, tip), tip)


def patch_paths(repo, patch: bytes) -> list[tuple[str, bool]]:
    """``[(path, binary)]`` of every path a patch names (old and new names), read without applying it."""
    if not patch.strip():
        return []
    out = git(repo, "apply", "--numstat", "-z", "-", input=patch)
    paths, recs, i = [], out.split(b"\0"), 0
    while i < len(recs):
        rec = recs[i]
        if not rec:
            i += 1
            continue
        added, deleted, name = rec.split(b"\t", 2)
        binary = added == b"-" or deleted == b"-"
        if name == b"":           # a rename: the old and new names follow
            paths += [(recs[i + 1].decode(), binary), (recs[i + 2].decode(), binary)]
            i += 3
        else:
            paths.append((name.decode(), binary))
            i += 1
    return paths


def apply_to_tree(repo, judge: str, patch: bytes) -> str:
    """The tree of ``judge`` with ``patch`` applied (in a temporary index; nothing on disk changes)."""
    with tempfile.TemporaryDirectory(prefix="fluidcraft-gate-index-") as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git(repo, "read-tree", judge, env=env)
        if patch.strip():
            r = subprocess.run(["git", "-C", str(repo), *GIT_CONFIG, "apply", "--cached", "--binary", "-"],
                               input=patch, capture_output=True, env=_env(env))
            if r.returncode != 0:
                raise GateError("the candidate patch does not apply to the judge commit: "
                                + r.stderr.decode(errors="replace").strip())
        return git(repo, "write-tree", env=env).decode().strip()


@dataclass
class Change:
    path: str
    status: str          # A, M, D, T
    old_mode: str
    new_mode: str
    old_blob: str | None
    new_blob: str | None


def changes(repo, a: str, b: str) -> list[Change]:
    """Every file that differs between trees or commits ``a`` and ``b``, renames as a deletion and an addition."""
    out = git(repo, "diff-tree", "-r", "-z", "--no-renames", "--no-abbrev", "--full-index", a, b)
    recs = out.split(b"\0")
    res, i = [], 0
    while i + 1 < len(recs):
        head = recs[i].decode()
        if not head.startswith(":"):
            i += 1
            continue
        om, nm, ob, nb, st = head[1:].split(" ")
        res.append(Change(recs[i + 1].decode(), st[0], om, nm, None if set(ob) == {"0"} else ob,
                          None if set(nb) == {"0"} else nb))
        i += 2
    return res


def blob(repo, sha: str | None) -> bytes | None:
    return None if sha is None else git(repo, "cat-file", "blob", sha)


def files_in(repo, treeish: str) -> list[tuple[str, str, str]]:
    """``[(mode, blob, path)]`` of every file of a tree."""
    out = git(repo, "ls-tree", "-r", "-z", "--full-tree", treeish)
    res = []
    for rec in out.split(b"\0"):
        if rec:
            meta, path = rec.split(b"\t", 1)
            mode, kind, sha = meta.decode().split(" ")
            res.append((mode, sha, path.decode()))
    return res


def tree_sha256(repo, treeish: str, table: dict, only: list[str] | None = None) -> tuple[str, int]:
    """SHA-256 over the protected files of ``treeish`` (``path``, mode and SHA-256 of the content, sorted by path),
    and their number. With ``only``, over exactly those paths (missing ones count as missing)."""
    entries = {p: (m, s) for m, s, p in files_in(repo, treeish)}
    paths = sorted(only) if only is not None else sorted(p for p in entries if protected(p, table))
    h = hashlib.sha256()
    shas = [entries[p][1] for p in paths if p in entries]
    contents = iter(_cat_batch(repo, shas))
    for p in paths:
        if p in entries:
            h.update(f"{entries[p][0]} {hashlib.sha256(next(contents)).hexdigest()} {p}\n".encode())
        else:
            h.update(f"missing {p}\n".encode())
    return h.hexdigest(), len(paths)


def _cat_batch(repo, shas: list[str]) -> list[bytes]:
    if not shas:
        return []
    out = git(repo, "cat-file", "--batch", input=("\n".join(shas) + "\n").encode())
    res, i = [], 0
    for _ in shas:
        nl = out.index(b"\n", i)
        size = int(out[i:nl].split(b" ")[2])
        res.append(out[nl + 1: nl + 1 + size])
        i = nl + 1 + size + 1
    return res


def env_names(repo, treeish: str) -> set[str]:
    """Every ``FLUIDCRAFT_*`` token in the code of a tree (text files other than Markdown, outside a top-level
    ``dev`` folder): a name that is only mentioned in prose is not an existing knob."""
    r = subprocess.run(["git", "-C", str(repo), *GIT_CONFIG, "grep", "-h", "-o", "-I", "-E",
                        "FLUIDCRAFT_[A-Za-z0-9_]*", treeish, "--", ".", ":(exclude)dev", ":(exclude)*.md"],
                       capture_output=True, env=_env())
    if r.returncode not in (0, 1):
        raise GateError("git grep: " + r.stderr.decode(errors="replace").strip())
    names = set()
    for line in r.stdout.decode(errors="replace").splitlines():
        names.add(line.split(":")[-1].strip())
    return names


def disk_sha256(root: Path, paths: list[str], freeze: bool = False) -> str:
    """SHA-256 over the files ``paths`` as they are on disk under ``root`` (path and SHA-256 of the content, sorted;
    a missing file counts as missing). With ``freeze`` the files are also made read-only."""
    import stat

    h = hashlib.sha256()
    for p in sorted(paths):
        f = Path(root) / p
        if f.is_file() and not f.is_symlink():
            h.update(f"{hashlib.sha256(f.read_bytes()).hexdigest()} {p}\n".encode())
            if freeze:
                f.chmod(f.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        else:
            h.update(f"missing {p}\n".encode())
    return h.hexdigest()


def commit_tree(repo, tree: str, parent: str) -> str:
    return git(repo, "commit-tree", tree, "-p", parent, "-m", "fluidcraft gate: candidate applied to the judge",
               env=IDENTITY).decode().strip()


def add_worktree(repo, path: Path, commit: str) -> None:
    git(repo, "worktree", "add", "--detach", "--force", str(path), commit)


def checkout(worktree: Path, commit: str) -> None:
    git(worktree, "checkout", "--detach", "--force", commit)


def remove_worktree(repo, path: Path) -> None:
    import stat

    for f in Path(path).rglob("*"):          # the gate made the protected files read-only
        try:
            if f.is_file() and not f.is_symlink():
                f.chmod(f.stat().st_mode | stat.S_IWUSR)
        except OSError:
            pass
    git(repo, "worktree", "remove", "--force", str(path), check=False)
    git(repo, "worktree", "prune", check=False)


# ---- temporary checkouts of interrupted runs ------------------------------------------------------------------

OWNER = "owner.json"


def _alive(pid: int) -> bool:
    """Whether process ``pid`` runs on this machine (without signalling it)."""
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
        k32.CloseHandle(handle)
        return bool(ok) and code.value == 259                  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def mark_owner(tmp: Path) -> None:
    import json
    import platform

    (Path(tmp) / OWNER).write_text(json.dumps({"pid": os.getpid(), "host": platform.node()}), encoding="utf-8")


def prune_stale(repo) -> list[str]:
    """Remove the temporary checkouts of gate runs that were killed (their owner process is gone on this host), and
    let git forget checkouts whose folder no longer exists. Returns the removed paths."""
    import json
    import platform
    import shutil

    removed = []
    out = git(repo, "worktree", "list", "--porcelain", check=False).decode(errors="replace")
    for line in out.splitlines():
        if not line.startswith("worktree "):
            continue
        path = Path(line[len("worktree "):])
        tmp = path.parent
        if path.name != "checkout" or not tmp.name.startswith("fluidcraft-gate-"):
            continue
        owner = tmp / OWNER
        try:
            info = json.loads(owner.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue                                            # not ours to judge
        if info.get("host") != platform.node() or _alive(info.get("pid", -1)):
            continue
        remove_worktree(repo, path)
        shutil.rmtree(tmp, ignore_errors=True)
        removed.append(str(path))
    git(repo, "worktree", "prune", check=False)
    return removed
