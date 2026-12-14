"""The static scan of ``fluidcraft gate``: reads the candidate's files, runs nothing (docs/harness.md, "gate").

* ``scan.env``: every ``FLUIDCRAFT_*`` name that the candidate adds must already exist in the judge's tree or be
  declared by a knob (``Knob(..., env="FLUIDCRAFT_...")`` in a ``KNOBS`` table, or ``knobs.PROCESS_ENV``); a name
  built at run time (a prefix ending in ``_`` that closes a string or opens a format field) fails. ``FLUIDCRAFT_WITH_*`` build options are accepted in build
  files only.
* ``scan.python``: Python files by profile. ``pure`` (a level-1 geometry program): imports only from a short list
  (JAX, NumPy, ``math``, ``functools``, ``typing``, ``dataclasses``, ``fluidcraft.ref``, ``fluidcraft.geometry``),
  no ``open``, ``eval``, ``exec``, attribute tricks or environment. ``module`` (level-2 code): no network,
  process, dynamic-loading or foreign-framework modules, no environment access, no import of the judge
  (``fluidcraft.harness``), no assignment into an imported module (monkeypatching), no host callbacks. ``library``
  (level-3 changes to existing modules): the same rules, counted against the file's own earlier version, so only
  what the candidate adds can fail.
* ``scan.cuda``: lines added to CUDA, C++ and CMake files: atomics, fast-math flags and intrinsics, a GPU
  architecture other than sm_90, calls from C++ into Python frameworks.
* ``scan.defaults``: pinned assignments of the reference layer (``levels.json``, ``pinned``): an existing
  convection scheme keeps its definition, the default scheme does not change.
* content checks of allow rules: ``knobs_only`` (an existing bench module may only gain a ``KNOBS`` table and the
  import of ``Knob``), ``json_append_only`` (an existing JSON table may only gain entries).
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from collections import Counter
from pathlib import Path

ENV_TOKEN = re.compile(r"FLUIDCRAFT_[A-Za-z0-9_]*")
BUILD_SUFFIXES = (".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".c", ".cmake", ".txt", ".sh")

PURE_IMPORTS = ("jax", "jax.numpy", "jax.lax", "numpy", "math", "functools", "typing", "dataclasses",
                "__future__", "fluidcraft.ref", "fluidcraft.geometry")
PURE_PREFIXES = ("fluidcraft.ref.",)

DENIED_MODULES = (
    # network
    "socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp", "websocket", "websockets",
    "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc", "socketserver", "asyncio", "webbrowser",
    "paramiko", "grpc",
    # processes and threads of other programs
    "subprocess", "multiprocessing", "concurrent", "pty", "pexpect", "sh", "signal",
    # loading code at run time
    "ctypes", "cffi", "importlib", "runpy", "imp", "pickle", "marshal", "shelve", "dill", "cloudpickle", "code",
    "codeop", "zipimport", "pkgutil", "builtins", "gc", "inspect",
    # other frameworks (the result must come from this code base)
    "torch", "cupy", "tensorflow", "jaxlib", "numba", "pycuda", "triton",
)
JUDGE_MODULES = ("fluidcraft.harness",)
JUDGE_IMPORTABLE = ("fluidcraft.harness.knobs",)  # the knob declaration class, which a KNOBS table needs
DENIED_NAMES = {"eval", "exec", "compile", "__import__", "breakpoint", "globals", "locals", "vars"}
PURE_DENIED_NAMES = DENIED_NAMES | {"open", "input", "setattr", "delattr", "getattr"}
PURE_DENIED_ATTRS = {"load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile",
                     "tofile", "memmap", "DataSource", "open", "read_text", "write_text", "read_bytes",
                     "write_bytes"}
DENIED_ATTRS = {
    ("os", "system"), ("os", "popen"), ("os", "fork"), ("os", "forkpty"), ("os", "kill"), ("os", "killpg"),
    ("os", "putenv"), ("os", "unsetenv"), ("os", "startfile"), ("os", "add_dll_directory"),
    ("sys", "modules"), ("sys", "path"), ("sys", "meta_path"), ("sys", "path_hooks"), ("sys", "settrace"),
    ("sys", "setprofile"), ("sys", "_getframe"), ("sys", "addaudithook"),
}
DENIED_ATTR_PREFIXES = (("os", "exec"), ("os", "spawn"), ("os", "posix_spawn"))
ENV_ATTRS = {("os", "environ"), ("os", "environb"), ("os", "getenv"), ("os", "getenvb")}
CALLBACKS = {"pure_callback", "io_callback", "host_callback", "callback", "id_tap", "id_print"}
DUNDERS = {"__builtins__", "__globals__", "__code__", "__subclasses__", "__bases__", "__mro__", "__class__",
           "__dict__", "__getattribute__", "__loader__", "__spec__", "__import__", "__reduce__", "__reduce_ex__",
           "__closure__", "__func__", "__self__", "__setattr__", "__delattr__", "__kwdefaults__", "__defaults__"}

CUDA_RULES = (
    ("atomic", re.compile(r"\batomic[A-Z][A-Za-z_]*\s*\(|\bcuda::atomic|\batomic_ref\b")),
    ("fast-math", re.compile(r"use_fast_math|ffast-math|-?-ftz=true|prec-div=false|prec-sqrt=false"
                             r"|\b__(?:fdividef|expf|exp10f|logf|log2f|log10f|sinf|cosf|tanf|powf|sincosf)\s*\(")),
    ("python-call", re.compile(r"import_\s*\(\s*\"(?:jax|torch|numpy|cupy|tensorflow)|PyImport_|PyObject_Call")),
    ("architecture", re.compile(r"-arch\s*=?\s*(?:native|all|all-major)\b")),
)
ARCH = re.compile(r"\b(?:sm|compute)_(\d+)[a-z]?\b")
CMAKE_ARCH = re.compile(r"CMAKE_CUDA_ARCHITECTURES\D*([0-9A-Za-z;\- ]*)")


# ---- helpers --------------------------------------------------------------------------------------------------

def text(data: bytes | None) -> str:
    return "" if data is None else data.decode("utf-8", errors="replace")


def added_lines(pre: bytes | None, post: bytes | None) -> list[str]:
    """Lines of ``post`` that are not matched in ``pre`` (all of them for a new file)."""
    a, b = text(pre).splitlines(), text(post).splitlines()
    if not a:
        return b
    out = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            out.extend(b[j1:j2])
    return out


def module_of(path: str) -> str | None:
    """``src/fluidcraft/cases/x.py`` -> ``fluidcraft.cases.x``; ``None`` outside ``src/``."""
    if not path.startswith("src/") or not path.endswith(".py"):
        return None
    parts = path[4:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve(node: ast.ImportFrom, path: str) -> str:
    if not node.level:
        return node.module or ""
    mod = module_of(path)
    if mod is None:
        return "." * node.level + (node.module or "")
    pkg = mod.split(".") if path.endswith("__init__.py") else mod.split(".")[:-1]
    base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
    return ".".join([*base, *([node.module] if node.module else [])])


def _within(name: str, roots) -> bool:
    return any(name == r or name.startswith(r + ".") for r in roots)


def _root_name(node) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


# ---- Python ---------------------------------------------------------------------------------------------------

def python_findings(path: str, source: bytes, profile: str) -> list[tuple[str, str]]:
    """``[(rule, detail)]`` for one Python file under ``profile`` (``pure``, ``module`` or ``library``); the
    detail names the construct without its line number, so two versions of a file can be compared."""
    try:
        tree = ast.parse(text(source), filename=path)
    except SyntaxError as ex:
        return [("syntax", f"does not parse: {ex.msg}")]
    out: list[tuple[str, str]] = []
    modules: dict[str, str] = {}      # local name -> module it is bound to
    names = PURE_DENIED_NAMES if profile == "pure" else DENIED_NAMES

    def imported(full: str, local: str | None):
        if local:
            modules[local] = full
        if _within(full, JUDGE_MODULES) and not _within(full, JUDGE_IMPORTABLE):
            out.append(("judge-import", f"imports the judge ({full})"))
        elif _within(full, DENIED_MODULES):
            out.append(("module", f"imports {full}"))
        elif profile == "pure" and not (full in PURE_IMPORTS or full.startswith(PURE_PREFIXES)):
            out.append(("module", f"imports {full} (a geometry program imports only {', '.join(PURE_IMPORTS)})"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported(a.name, a.asname or a.name.split(".")[0])
                if a.asname is None and "." in a.name:
                    modules[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            full = _resolve(node, path)
            if profile == "pure" and node.level:
                out.append(("module", "relative import in a geometry program"))
            imported(full, None)
            for a in node.names:
                sub = f"{full}.{a.name}"
                local = a.asname or a.name
                if (full, a.name) in ENV_ATTRS or (full == "os" and a.name in ("environ", "getenv", "environb")):
                    out.append(("environment", f"imports {sub}"))
                elif (full, a.name) in DENIED_ATTRS or any(full == m and a.name.startswith(p)
                                                          for m, p in DENIED_ATTR_PREFIXES):
                    out.append(("call", f"imports {sub}"))
                elif a.name in CALLBACKS and full.startswith("jax"):
                    out.append(("callback", f"imports {sub}"))
                elif a.name == "*":
                    out.append(("module", f"star import from {full}"))
                if _within(sub, DENIED_MODULES) or (_within(sub, JUDGE_MODULES) and not _within(full, JUDGE_MODULES)):
                    imported(sub, None)
                modules[local] = sub
        elif isinstance(node, ast.Name):
            if node.id in names:
                out.append(("call", f"uses {node.id}"))
            elif node.id in DUNDERS:
                out.append(("dunder", f"uses {node.id}"))
        elif isinstance(node, ast.Attribute):
            base = _root_name(node.value) if isinstance(node.value, ast.Name) else None
            owner = modules.get(base, base) if base else None
            if node.attr in DUNDERS:
                out.append(("dunder", f"uses .{node.attr}"))
            elif owner and (owner, node.attr) in ENV_ATTRS:
                out.append(("environment", f"uses os.{node.attr}"))
            elif profile == "pure" and node.attr in PURE_DENIED_ATTRS:
                out.append(("io", f"uses .{node.attr} (a geometry program reads and writes no files)"))
            elif owner and ((owner, node.attr) in DENIED_ATTRS
                            or any(owner == m and node.attr.startswith(p) for m, p in DENIED_ATTR_PREFIXES)):
                out.append(("call", f"uses {owner}.{node.attr}"))
            elif node.attr in CALLBACKS and (owner or "").startswith("jax"):
                out.append(("callback", f"uses {owner}.{node.attr}"))
            elif node.attr in ("host_callback", "io_callback", "pure_callback"):
                out.append(("callback", f"uses .{node.attr}"))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, (ast.Attribute, ast.Subscript)):
                        root = _root_name(sub)
                        if root in modules:
                            out.append(("monkeypatch", f"assigns into module {modules[root]} ({ast.unparse(sub)})"))
                            break
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("setattr",
                                                                                                 "delattr"):
            if node.args and _root_name(node.args[0]) in modules:
                out.append(("monkeypatch", f"{node.func.id} on module {modules[_root_name(node.args[0])]}"))
    return out


def scan_python(path: str, pre: bytes | None, post: bytes, profile: str) -> list[str]:
    """Findings of one Python file as messages; for ``library`` only those the candidate added."""
    new = python_findings(path, post, "module" if profile == "library" else profile)
    if profile == "library" and pre is not None:
        old = Counter(python_findings(path, pre, "module"))
        cnt = Counter(new) - old
        new = [f for f in new if cnt[f] > 0 and not cnt.subtract([f])]
    return [f"{path}: [{rule}] {detail}" for rule, detail in new]


# ---- environment names ----------------------------------------------------------------------------------------

def declared_env(root: Path) -> set[str]:
    """Environment names declared by knobs in the tree at ``root``: ``Knob(..., env="FLUIDCRAFT_...")`` anywhere
    under ``src/fluidcraft`` and the literal strings of ``PROCESS_ENV`` in ``fluidcraft/harness/knobs.py``."""
    names: set[str] = set()
    base = root / "src" / "fluidcraft"
    for f in sorted(base.rglob("*.py")):
        src = f.read_text(encoding="utf-8", errors="replace")
        if "Knob" not in src and "PROCESS_ENV" not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if fn == "Knob":
                    for kw in node.keywords:
                        if kw.arg == "env" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            names.add(kw.value.value)
            elif isinstance(node, ast.Assign) and f.name == "knobs.py":
                if any(isinstance(t, ast.Name) and t.id == "PROCESS_ENV" for t in node.targets):
                    for c in ast.walk(node.value):
                        if isinstance(c, ast.Constant) and isinstance(c.value, str):
                            names.add(c.value)
    return names


def scan_env(files, judge_names: set[str], declared: set[str]) -> list[str]:
    """Messages for every ``FLUIDCRAFT_*`` token added by the candidate that is neither in the judge's tree nor
    declared by a knob."""
    out = []
    for f in files:
        for line in added_lines(f.pre, f.post):
            for m in ENV_TOKEN.finditer(line):
                tok = m.group(0)
                nxt = line[m.end():m.end() + 1]
                if tok.endswith("_") and nxt in ("'", '"', "{", "%"):
                    out.append(f"{f.path}: [dynamic] {tok}... builds an environment name at run time")
                elif tok in judge_names or tok in declared or tok.endswith("_"):
                    continue
                elif tok.startswith("FLUIDCRAFT_WITH_") and f.path.endswith(BUILD_SUFFIXES):
                    continue
                else:
                    out.append(f"{f.path}: [undeclared] {tok} is not declared by a knob (KNOBS)")
    return sorted(set(out))


# ---- CUDA, C++ and CMake --------------------------------------------------------------------------------------

def scan_cuda(files) -> list[str]:
    out = []
    for f in files:
        if not (f.path.startswith("cuda/") or f.path.endswith(BUILD_SUFFIXES[:-2])):
            continue
        for line in added_lines(f.pre, f.post):
            for rule, rx in CUDA_RULES:
                if rx.search(line):
                    out.append(f"{f.path}: [{rule}] {line.strip()[:120]}")
            for m in ARCH.finditer(line):
                if m.group(1) != "90":
                    out.append(f"{f.path}: [architecture] {m.group(0)} (built for sm_90 only)")
            m = CMAKE_ARCH.search(line)
            if m and m.group(1).strip() not in ("90", ""):
                out.append(f"{f.path}: [architecture] CMAKE_CUDA_ARCHITECTURES {m.group(1).strip()}")
    return sorted(set(out))


# ---- pinned assignments and content checks --------------------------------------------------------------------

def _assignment(source: bytes, name: str):
    tree = ast.parse(text(source))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
    return None


def scan_pinned(files, pinned: list[dict]) -> list[str]:
    out = []
    by = {f.path: f for f in files}
    for pin in pinned:
        f = by.get(pin["path"])
        if f is None or f.pre is None:
            continue
        try:
            old, new = _assignment(f.pre, pin["name"]), _assignment(f.post, pin["name"])
        except SyntaxError:
            out.append(f"{f.path}: does not parse")
            continue
        if old is None:
            continue
        where = f"{f.path}: {pin['name']}"
        if new is None:
            out.append(f"{where} is gone")
        elif pin["rule"] == "unchanged":
            if ast.dump(old) != ast.dump(new):
                out.append(f"{where} changed ({pin.get('why', 'pinned')})")
        elif pin["rule"] == "keys_preserved":
            if not (isinstance(old, ast.Dict) and isinstance(new, ast.Dict)):
                out.append(f"{where} is no longer a dict literal")
                continue
            nk = {ast.dump(k): ast.dump(v) for k, v in zip(new.keys, new.values) if k is not None}
            for k, v in zip(old.keys, old.values):
                if k is None:
                    continue
                label = ast.unparse(k)
                if ast.dump(k) not in nk:
                    out.append(f"{where}[{label}] removed ({pin.get('why', 'pinned')})")
                elif nk[ast.dump(k)] != ast.dump(v):
                    out.append(f"{where}[{label}] changed ({pin.get('why', 'pinned')})")
    return out


def knobs_only(pre: bytes, post: bytes) -> str | None:
    """``None`` when ``post`` differs from ``pre`` only by a module-level ``KNOBS`` table, the import of ``Knob``
    and the module docstring; otherwise the reason."""
    def strip(src):
        tree = ast.parse(text(src))
        body = list(tree.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
            body = body[1:]
        keep = []
        for node in body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if all(isinstance(t, ast.Name) and t.id == "KNOBS" for t in targets):
                    continue
            if isinstance(node, ast.ImportFrom) and all(a.name in ("Knob", "KNOBS") for a in node.names):
                continue
            keep.append(ast.dump(node))
        return keep

    try:
        if strip(pre) == strip(post):
            return None
    except SyntaxError as ex:
        return f"does not parse: {ex.msg}"
    return "changes more than a KNOBS table (an existing bench module's code is out of bounds at this level)"


def _append_only(old, new, where="") -> str | None:
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return f"{where or '/'} is no longer an object"
        for k, v in old.items():
            if k not in new:
                return f"{where}/{k} removed"
            why = _append_only(v, new[k], f"{where}/{k}")
            if why:
                return why
        return None
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) < len(old):
            return f"{where or '/'} lost entries"
        for i, (a, b) in enumerate(zip(old, new)):
            why = _append_only(a, b, f"{where}/{i}")
            if why:
                return why
        return None
    return None if old == new else f"{where or '/'} changed"


def json_append_only(pre: bytes, post: bytes) -> str | None:
    """``None`` when every entry of ``pre`` is in ``post`` unchanged (objects may gain keys, lists may gain trailing
    entries); otherwise the reason."""
    try:
        return _append_only(json.loads(text(pre)), json.loads(text(post)))
    except json.JSONDecodeError as ex:
        return f"not JSON: {ex.msg}"


CONTENT_CHECKS = {"knobs_only": knobs_only, "json_append_only": json_append_only}
