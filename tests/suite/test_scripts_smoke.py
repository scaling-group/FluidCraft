"""Smoke tests of the scripts and the case modules: every link a rename can break is exercised.

* Every script under ``checks/``, ``benchmarks/``, ``examples/`` (and their homes in a checkout, ``tests/checks`` and
  ``tests/benchmarks``) is found by a glob at test time, so a new script is covered without editing this file.
  - Every first-party import in it (also the ones inside functions) resolves: the module is found and the imported
    name exists.
  - A script with a command line (``argparse`` behind ``if __name__ == "__main__"``) runs ``--help`` in a subprocess.
  - Any other script whose top level only defines things is imported in a subprocess (its ``__main__`` block does
    not run).
  A script that needs the CUDA extensions or a GPU is skipped when they are missing; a missing first-party module or
  name is never skipped.
* Every module of every case subpackage (``fluidcraft.cases.*``, found by a glob) imports, and its ``CASES`` entries
  resolve: a mapping names callables, a sequence names the choices of the module's ``main``.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import pkgutil
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

# the repository root (the folder of pyproject.toml), wherever under tests/ this file sits
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
SCRIPT_DIRS = ("checks", "benchmarks", "examples", "tests/checks", "tests/benchmarks")
# the top-level packages of the repository; imports of any other top-level name are third-party
FIRST_PARTY = ("fluidcraft", "tests", "examples")
TIMEOUT = 300


def _scripts() -> list[Path]:
    out = set()
    for d in SCRIPT_DIRS:
        base = ROOT / d
        if base.is_dir():
            out.update(p for p in base.rglob("*.py") if "__pycache__" not in p.parts and p.name != "__init__.py")
    return sorted(out)


SCRIPTS = _scripts()


def _id(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__"
            and any(isinstance(c, ast.Constant) and c.value == "__main__" for c in t.comparators))


def _uses_argparse(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "argparse" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "argparse":
            return True
    return False


_DEFINING = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign,
             ast.AnnAssign, ast.AugAssign, ast.If, ast.Try, ast.Pass)


def _defines_only(tree: ast.Module) -> bool:
    """True when the top level holds only imports, definitions and assignments without a command-line read."""
    for node in tree.body:
        if _is_main_guard(node):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            f = node.value.func
            # sys.path.insert(...) / jax.config.update(...) and the like set up the import, they run nothing
            if isinstance(f, ast.Attribute) and f.attr in ("insert", "append", "update", "filterwarnings",
                                                           "setdefault", "simplefilter"):
                continue
            return False
        if not isinstance(node, _DEFINING):
            return False
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if any(isinstance(sub, ast.Attribute) and sub.attr == "argv" for sub in ast.walk(node)):
            return False
    return True


def _mode(path: Path) -> str:
    tree = _tree(path)
    guarded = any(_is_main_guard(n) for n in tree.body)
    if guarded and _uses_argparse(tree):
        return "help"
    if _defines_only(tree):
        return "import"
    return "static"


def _module_name(path: Path) -> str | None:
    """``tests.checks.step2d_lockstep`` for a script of a package, else None (``examples`` are plain scripts)."""
    rel = path.relative_to(ROOT).with_suffix("")
    parent = path.parent
    while parent != ROOT:
        if not (parent / "__init__.py").exists():
            return None
        parent = parent.parent
    return ".".join(rel.parts)


def _src_dir() -> Path:
    import fluidcraft

    return Path(fluidcraft.__file__).resolve().parents[1]


def _env() -> dict:
    env = dict(os.environ)
    paths = [str(_src_dir()), str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["MPLBACKEND"] = "Agg"
    return env


# a missing compiled extension (``_fluidcraft_<name>``) or GPU: skip; any other import or name error: fail
_EXT_MISSING = re.compile(r"(ModuleNotFoundError|ImportError): .*\b_fluidcraft_\w+")
_LINK_ERROR = re.compile(r"^(ModuleNotFoundError|ImportError|AttributeError|NameError|SyntaxError|"
                         r"IndentationError|TypeError)\b", re.M)
_MISSING_MODULE = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")
_NEEDS_DEVICE = re.compile(r"cuda|gpu|extension|nvcc|not built|unavailable|no device", re.I)


def _last_error(text: str) -> str:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _run(cmd: list[str], cwd: Path) -> None:
    try:
        r = subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True, text=True, timeout=TIMEOUT,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        pytest.fail(f"{cmd[1:]} did not finish within {TIMEOUT} s")
    if r.returncode == 0:
        return
    out = (r.stderr or "") + (r.stdout or "")
    last = _last_error(r.stderr or r.stdout or "")
    if _EXT_MISSING.search(out):
        pytest.skip(f"needs a CUDA extension: {last}")
    missing = _MISSING_MODULE.match(last)
    if missing and missing.group(1).split(".")[0] not in FIRST_PARTY:
        pytest.skip(f"an optional third-party package is not installed: {last}")
    if not _LINK_ERROR.match(last) and _NEEDS_DEVICE.search(last):
        pytest.skip(f"needs CUDA or a GPU: {last}")
    pytest.fail(f"exit {r.returncode}: {last}\n{out[-4000:]}")


# --------------------------------------------------------------------------- imports resolve (static, in process)

def _local_names(path: Path) -> set[str]:
    """Top-level names of helper modules next to the script or one folder up (``examples/showcases/_launch``)."""
    names = set()
    for d in (path.parent, path.parent.parent):
        names.update(p.stem for p in d.glob("*.py"))
    return names


def _imports(path: Path) -> list[tuple[str, str | None, int]]:
    """``[(module, name or None, line)]`` of every absolute first-party or local import in the file."""
    local = _local_names(path)
    out = []
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top in FIRST_PARTY or top in local:
                    out.append((a.name, None, node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in FIRST_PARTY or top in local:
                out.extend((node.module, a.name, node.lineno) for a in node.names if a.name != "*")
    return out


def _resolve(module: str, name: str | None, local_dirs: list[str]) -> str | None:
    """None when ``module`` (and ``name`` in it) resolve, else the reason."""
    added = [d for d in local_dirs if d not in sys.path]
    sys.path[:0] = added
    try:
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError) as e:
            return f"{module}: {e}"
        if spec is None:
            return f"no module {module}"
        if name is None:
            return None
        try:
            if importlib.util.find_spec(f"{module}.{name}") is not None:
                return None
        except (ImportError, ValueError):
            pass
        try:
            mod = importlib.import_module(module)
        except ImportError as e:
            if _EXT_MISSING.search(f"ImportError: {e}"):
                pytest.skip(f"{module} needs a CUDA extension: {e}")
            return f"import {module}: {type(e).__name__}: {e}"
        if not hasattr(mod, name):
            return f"{module} has no {name}"
        return None
    finally:
        for d in added:
            if d in sys.path:
                sys.path.remove(d)


@pytest.mark.parametrize("path", SCRIPTS, ids=_id)
def test_script_imports_resolve(path):
    local_dirs = [str(path.parent), str(path.parent.parent)]
    bad = []
    for module, name, line in _imports(path):
        why = _resolve(module, name, local_dirs)
        if why:
            bad.append(f"line {line}: {why}")
    assert not bad, "\n".join(bad)


# --------------------------------------------------------------------------- the command line or the import runs

@pytest.mark.parametrize("path", SCRIPTS, ids=_id)
def test_script_runs(path):
    mode = _mode(path)
    if mode == "static":
        pytest.skip("its top level runs the script (no __main__ block); the imports are checked statically")
    if mode == "help":
        _run([sys.executable, str(path), "--help"], cwd=ROOT)
        return
    mod = _module_name(path)
    if mod is not None:
        code = f"import importlib; importlib.import_module({mod!r})"
    else:
        code = (f"import runpy, sys; sys.path.insert(0, {str(path.parent)!r}); "
                f"runpy.run_path({str(path)!r}, run_name='_smoke')")
    _run([sys.executable, "-c", code], cwd=ROOT)


# --------------------------------------------------------------------------- the case subpackages

def _case_modules() -> list[str]:
    base = ROOT / "src" / "fluidcraft" / "cases"
    if not base.is_dir():
        base = _src_dir() / "fluidcraft" / "cases"
    out = []
    for sub in sorted(p for p in base.iterdir() if (p / "__init__.py").exists()):
        pkg = f"fluidcraft.cases.{sub.name}"
        out.extend(f"{pkg}.{info.name}" for info in pkgutil.iter_modules([str(sub)]) if not info.ispkg)
    return sorted(out)


CASE_MODULES = _case_modules()


def test_case_modules_found():
    assert CASE_MODULES, "no module under fluidcraft.cases.*"


@pytest.mark.parametrize("name", CASE_MODULES)
def test_case_module_imports_and_cases_resolve(name):
    try:
        mod = importlib.import_module(name)
    except ImportError as e:
        if _EXT_MISSING.search(f"ImportError: {e}"):
            pytest.skip(f"needs a CUDA extension: {e}")
        raise
    cases = getattr(mod, "CASES", None)
    if cases is None:
        return
    if isinstance(cases, Mapping):
        bad = []
        for key, entry in cases.items():
            target = getattr(mod, entry, None) if isinstance(entry, str) else entry
            if not callable(target):
                bad.append(f"{key!r}: {entry!r} is not callable")
        assert not bad, f"{name}.CASES: " + "; ".join(bad)
    else:
        # a sequence of the names the module's command line dispatches on
        assert all(isinstance(c, str) for c in cases), f"{name}.CASES: neither a mapping nor names"
        assert callable(getattr(mod, "main", None)), f"{name}.CASES names choices but the module has no main()"


def test_case_registry_lists_every_case_module():
    """The registry's view (module names unique across the physics subpackages) matches the glob."""
    from fluidcraft import case_registry

    listed = {f"{pkg}.{m}" for pkg, m in case_registry.modules() if pkg.startswith("fluidcraft.cases.")}
    globbed = {m for m in CASE_MODULES if m.split(".")[2] in {p.split(".")[-1] for p in case_registry.PACKAGES}}
    assert listed == globbed
