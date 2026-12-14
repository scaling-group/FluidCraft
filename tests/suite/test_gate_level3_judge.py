"""``fluidcraft gate --scope operator`` and the level-3 pipeline it runs (``fluidcraft.harness.gates.operators``): the measurements
run in 64-bit floats in a child interpreter, ``criteria.frozen`` reads the criteria's history from the candidate's
own commits (not from the single commit of the gate's checkout), and the quick regression runs record the scheme
they used and fail when the "on" run never used the option."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import types
from pathlib import Path

import pytest

from fluidcraft.harness import gate_pipeline
from fluidcraft.harness.operators import gates as op
from fluidcraft.harness.gates import Context, FileChange, operators

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "src" / "fluidcraft" / "harness"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
NAME = "demo-scheme"
CODE = {"tests/suite/test_demo_scheme.py": "def test_demo():\n    assert 2 + 2 == 4\n"}


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "user.name=test",
                        "-c", "user.email=gate-test", *args], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout.decode().strip()


def write(repo: Path, files: dict):
    for rel, data in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())


def frozen_criteria(scratch: Path, option: str = "quick") -> dict:
    """The three files of frozen criteria, written by ``operator init`` elsewhere (bytes, so that the copies in a
    repository are writable and hash the same)."""
    scratch.mkdir(parents=True, exist_ok=True)
    op.init(scratch, NAME, "convection", option)
    folder = scratch / "cases" / NAME
    return {f"cases/{NAME}/{f}": (folder / f).read_bytes() for f in (*op.CRITERIA_FILES, op.LOCK_FILE)}


def start(repo: Path):
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    write(repo, {"README": "x\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "start")


def commit(repo: Path, files: dict, msg: str) -> str:
    write(repo, files)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def history_row(root, **kw):
    rows = {r["name"]: r for r in op.gate_criteria_frozen(op.Context(root, NAME, 1, **kw))}
    return rows["criteria.frozen.history"]


# ---------------------------------------------------------------------------- 1. 64-bit floats in the child

def test_the_child_interpreter_measures_in_64_bit_floats():
    """The trial's ``gate --scope operator`` ran ``ref.triad`` in the judge's process in 32-bit floats (JVP 2.6e-4, dot
    test 1.2e-7); the child runs it as ``operator gate`` does."""
    ctx = Context(level=3, root=ROOT, judge_commit="-", files=[], tables={}, nonce=11)
    p = ctx.python(operators.child_code(ROOT, "weno3", 11, None, stages=["ref.triad"]), timeout=900)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith(operators.MARK)]
    assert lines, p.stderr[-3000:]
    rep = json.loads(lines[-1][len(operators.MARK):])
    assert rep["environment"]["x64"] is True
    rows = {r["name"]: r for r in rep["checks"]}
    assert rows["ref.triad.jvp_fd"]["verdict"] == "pass", rows
    assert rows["ref.triad.vjp_dot"]["verdict"] == "pass", rows
    assert rows["ref.triad.vjp_dot"]["value"] < 1e-12


def _fake_ctx(kind="commit", tip="abc123", repo="/somewhere"):
    files = [FileChange(f"cases/{NAME}/criteria.json", "A", None, b"{}")]
    return Context(level=3, root=Path("/checkout"), judge_commit="-", files=files, tables={}, nonce=5,
                   repo=None if repo is None else Path(repo), candidate={"kind": kind, "ref": "x", "base": "b",
                                                                         "tip": tip})


def test_the_registered_gates_take_their_rows_from_one_child_run():
    ctx = _fake_ctx()
    calls = []
    report = {"checks": [op.row("criteria.frozen.hash", 1, "equal", "pass", gate="criteria.frozen"),
                         op.row("ref.triad.jvp_fd", 1e-10, 1e-6, "pass", gate="ref.triad")],
              "environment": {"x64": True}}

    def python(code, timeout=None, args=()):
        calls.append(code)
        return types.SimpleNamespace(stdout="noise\n" + operators.MARK + json.dumps(report) + "\n", stderr="",
                                     returncode=0)

    ctx.python = python
    frozen = operators._adapt("criteria.frozen")(ctx)
    triad = operators._adapt("ref.triad")(ctx)
    assert len(calls) == 1                                       # one child for the whole pipeline
    assert "keep_going=True" in calls[0] and "abc123" in calls[0]
    assert [r["name"] for r in triad] == ["ref.triad.jvp_fd"]
    assert [r["name"] for r in frozen] == ["criteria.frozen.hash", "operator.environment"]
    assert frozen[-1]["verdict"] == "pass"


def test_a_child_in_32_bit_floats_or_without_a_report_fails():
    ctx = _fake_ctx()
    ctx.python = lambda code, timeout=None, args=(): types.SimpleNamespace(
        stdout=operators.MARK + json.dumps({"checks": [], "environment": {"x64": False}}), stderr="", returncode=0)
    assert operators._adapt("criteria.frozen")(ctx)[-1]["verdict"] == "fail"
    ctx = _fake_ctx()
    ctx.python = lambda code, timeout=None, args=(): types.SimpleNamespace(stdout="", stderr="boom", returncode=1)
    (r,) = operators._adapt("ref.order")(ctx)
    assert r["verdict"] == "fail" and "boom" in r["note"]


def test_where_the_history_is_read():
    assert operators.history(_fake_ctx("commit")) == {"root": str(Path("/somewhere")), "head": "abc123",
                                               "working_tree": False}
    assert operators.history(_fake_ctx("worktree"))["working_tree"] is True
    assert "none" in operators.history(_fake_ctx("patch", tip=None))
    assert operators.history(_fake_ctx("commit", repo=None)) is None


# ---------------------------------------------------------------------------- 2. the criteria history

@needs_git
def test_history_is_read_from_the_candidates_commits(tmp_path):
    crit = frozen_criteria(tmp_path / "scratch")
    repo = tmp_path / "repo"
    start(repo)
    commit(repo, crit, "criteria alone")
    tip = commit(repo, CODE, "code of the option")
    # the gate's checkout: the whole candidate applied as one commit on the judge
    checkout = tmp_path / "checkout"
    start(checkout)
    commit(checkout, {**crit, **CODE}, "fluidcraft gate: candidate applied to the judge")
    assert history_row(checkout)["verdict"] == "fail"           # what the trial saw: the checkout's single commit
    row = history_row(checkout, history={"root": str(repo), "head": tip, "working_tree": False})
    assert row["verdict"] == "pass", row
    assert row["value"]["history_of"] == tip


@needs_git
def test_criteria_committed_with_the_code_fail_in_the_candidates_history(tmp_path):
    crit = frozen_criteria(tmp_path / "scratch")
    repo = tmp_path / "repo"
    start(repo)
    tip = commit(repo, {**crit, **CODE}, "criteria and code together")
    row = history_row(repo, history={"root": str(repo), "head": tip, "working_tree": False})
    assert row["verdict"] == "fail" and row["value"]["commits_not_alone"] == [tip]


@needs_git
def test_a_patch_file_has_no_history_and_local_edits_count_for_a_working_tree(tmp_path):
    crit = frozen_criteria(tmp_path / "scratch")
    repo = tmp_path / "repo"
    start(repo)
    commit(repo, crit, "criteria alone")
    tip = commit(repo, CODE, "code")
    row = history_row(repo, history={"none": "the candidate is a patch file, which has no commits"})
    assert row["verdict"] == "fail" and "patch file" in row["note"]
    md = repo / "cases" / NAME / "criteria.md"
    md.write_bytes(md.read_bytes() + b"\nedited later\n")
    assert history_row(repo, history={"root": str(repo), "head": tip, "working_tree": True})["verdict"] == "fail"
    assert history_row(repo, history={"root": str(repo), "head": tip, "working_tree": False})["verdict"] == "pass"


@pytest.fixture(scope="module")
def judge_repo(tmp_path_factory):
    """A judge commit with this tree's harness package; level 3 builds the judge's own gates and the operator
    gates only (the reference layer is absent, so the measuring stages fail; ``criteria.frozen`` is what is read)."""
    root = tmp_path_factory.mktemp("judge3") / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    shutil.copytree(HARNESS, root / "src" / "fluidcraft" / "harness",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(ROOT / "src" / "fluidcraft" / "__init__.py", root / "src" / "fluidcraft" / "__init__.py")
    levels = json.loads((HARNESS / "gates" / "levels.json").read_text(encoding="utf-8"))
    for lv in levels["levels"].values():
        lv["gates"] = [g for g in lv["gates"] if g.get("owner") in ("judge", "operator")]
    gdir = root / "src" / "fluidcraft" / "harness" / "gates"
    for f in gdir.iterdir():
        if f.name not in ("__init__.py", "integrity.py", "levels.json", "operators.py", "operators.json"):
            f.unlink()
    (gdir / "levels.json").write_text(json.dumps(levels, indent=1), encoding="utf-8")
    write(root, {"README.md": "judge\n", "tests/suite/test_existing.py": "def test_one():\n    assert True\n"})
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "judge")
    return root


def _branch(repo: Path, name: str, commits: list[dict]) -> str:
    git(repo, "checkout", "-q", "-b", name, "main")
    try:
        for k, files in enumerate(commits):
            commit(repo, files, f"{name} {k}")
    finally:
        git(repo, "checkout", "-q", "main")
    return name


def _gate(repo: Path, candidate: str, out: Path) -> dict:
    ns = argparse.Namespace(candidate=candidate, scope="operator", judge="main", repo=repo, seed=7, heldout=None, out=out,
                            keep=False, timeout=900.0)
    gate_pipeline.main(ns)
    return json.loads(out.read_text(encoding="utf-8"))


@needs_git
def test_gate_level3_reads_the_freeze_from_the_candidates_commits(judge_repo, tmp_path):
    crit = frozen_criteria(tmp_path / "scratch")
    good = _branch(judge_repo, "frozen-first", [crit, CODE])
    bad = _branch(judge_repo, "frozen-with-code", [{**crit, **CODE}])
    rows = {r["name"]: r for r in _gate(judge_repo, good, tmp_path / "good.json")["checks"]}
    assert rows["judge.paths"]["verdict"] == "pass", rows["judge.paths"]
    assert rows["criteria.frozen.hash"]["verdict"] == "pass"
    assert rows["criteria.frozen.history"]["verdict"] == "pass", rows["criteria.frozen.history"]
    assert rows["operator.environment"]["value"]["x64"] is True
    rows = {r["name"]: r for r in _gate(judge_repo, bad, tmp_path / "bad.json")["checks"]}
    assert rows["criteria.frozen.history"]["verdict"] == "fail"


# ---------------------------------------------------------------------------- 3. the scheme of the regression runs

def _regress_ctx(tmp_path, cases):
    op.init(tmp_path, NAME, "convection", "weno3", draft=True)
    path = tmp_path / "cases" / NAME / "criteria.json"
    crit = json.loads(path.read_text(encoding="utf-8"))
    crit["regression"] = {"quick": list(cases), "full": []}
    path.write_text(json.dumps(crit), encoding="utf-8")
    return op.Context(tmp_path, NAME, 1, regress="quick")


def test_quick_regression_records_and_checks_the_scheme_it_ran(tmp_path, monkeypatch):
    from fluidcraft import cli
    from fluidcraft.harness import report_checks
    from fluidcraft.ref import ops

    def follows_the_default(quick=False):
        ops.convection(None)                     # a step built with the default scheme
        return {}

    def pinned_central(quick=False):
        ops.convection("central")                # a case that names its scheme itself
        return {}

    cases = {"fake.F1": follows_the_default, "fake.F2": pinned_central}
    monkeypatch.setattr(cli, "discover_tables", lambda: {})
    monkeypatch.setattr(cli, "discover_cases", lambda: cases)
    monkeypatch.setattr(cli, "_harness_case", lambda case, tables, registry: (case, None))
    monkeypatch.setattr(report_checks, "run_case", lambda run, key, quick, entry: (
        run(quick=quick), {"verdict": "pass", "checks": [], "report_sha256": "-",
                           "convection_default": ops.convection_name()})[1])
    rows = {r["name"]: r for r in op.gate_regress_catalogue(_regress_ctx(tmp_path, cases))}
    one, two = rows["regress.catalogue.quick.fake.F1"], rows["regress.catalogue.quick.fake.F2"]
    assert one["verdict"] == "pass", one
    assert one["value"]["on"]["scheme"] == "weno3" and one["value"]["on"]["schemes_built"] == ["weno3"]
    assert one["value"]["on"]["report_convection_default"] == "weno3"
    assert one["value"]["off"]["schemes_built"] == [ops.convection_name()]
    assert two["verdict"] == "fail" and "on run built" in two["note"]
    assert type(ops.CONVECTION) is dict              # the recorder is removed


def test_a_full_size_report_that_names_no_scheme_is_not_the_options_run(tmp_path):
    op.init(tmp_path, NAME, "convection", "weno3", draft=True)
    path = tmp_path / "cases" / NAME / "criteria.json"
    crit = json.loads(path.read_text(encoding="utf-8"))
    crit["regression"] = {"quick": [], "full": [{"case": "cylinder_re100_2d.run", "path": "st", "range": [0.1, 0.2], "run": ""}]}
    path.write_text(json.dumps(crit), encoding="utf-8")
    verdicts = {}
    for label, extra in (("none", {}), ("default", {"convection_default": "weno3"}),
                         ("knob", {"convection": "weno3", "convection_default": "quick"})):
        f = tmp_path / f"{label}.json"
        f.write_text(json.dumps({"st": 0.15, **extra}), encoding="utf-8")
        (r,) = op.gate_regress_catalogue(op.Context(tmp_path, NAME, 1, regress_reports={"cylinder_re100_2d.run": str(f)},
                                                    regress="full"))
        verdicts[label] = r["verdict"]
    assert verdicts == {"none": "fail", "default": "pass", "knob": "pass"}
