"""``fluidcraft gate`` (fluidcraft.harness.gate_pipeline): the judge checkout, the allowed paths, the static scan, the gate
registry and the held-out generators. The pipeline tests build a small git repository whose judge commit carries
this tree's harness package, a stand-in reference layer, a bench module, tests, CUDA files and one demonstration
gate, then gate candidate branches and patch files against it, including adversarial ones (a candidate that edits
a threshold, touches a protected file or adds a hidden environment knob). Standard library and git only, apart from
the generator tests, which need NumPy."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from fluidcraft.harness import allowed_paths, gate_pipeline, scan
from fluidcraft.harness import git as hgit
from fluidcraft.harness.gates import load_tables
from fluidcraft.harness.nonce import derive_seed

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "src" / "fluidcraft" / "harness"

DEMO_GATE = '''
import json
from . import check, register


@register("demo.limit", evidence="E1", owner="test")
def demo(ctx):
    seed = ctx.seed("demo")
    proc = ctx.python("import tomllib, glob, json\\n"
                      "vals = [tomllib.load(open(f, 'rb'))['knobs']['x'] for f in sorted(glob.glob('cases/*/case.toml'))]\\n"
                      "print(json.dumps(vals))")
    vals = json.loads(proc.stdout)
    tamper = ctx.python("import tomllib, glob, os, stat\\n"
                        "for f in glob.glob('cases/*/case.toml'):\\n"
                        "    if tomllib.load(open(f, 'rb'))['knobs'].get('tamper'):\\n"
                        "        t = 'src/fluidcraft/harness/gates/zz_demo.json'\\n"
                        "        os.chmod(t, stat.S_IWUSR | stat.S_IRUSR)\\n"
                        "        open(t, 'w').write('{}')\\n")
    assert tamper.returncode == 0, tamper.stderr
    limit = ctx.threshold("demo.limit")
    worst = max(vals) if vals else 0.0
    return check("demo.limit", {"worst": worst, "seed": seed}, limit, "pass" if worst <= limit else "fail")
'''

OPS = '''"""Stand-in reference layer."""
import os


def central(u):
    return u


def quick(u):
    return 2 * u


CONVECTION = {
    "central": central,
    "quick": quick,
}

DEFAULT_CONVECTION = "quick"
TRACE = os.environ.get("FLUIDCRAFT_TRACE")
'''

B3 = '''"""Stand-in bench module."""
import os

CASE = os.environ.get("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE", "re100kc5")


def run(quick=False):
    return {"case": CASE, "passed": True}


CASES = {"run": run}
'''


def git(repo, *args, input=None):
    r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "user.name=test",
                        "-c", "user.email=gate-test", *args], capture_output=True, input=input)
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout.decode()


def write(repo: Path, files: dict):
    for rel, data in files.items():
        p = repo / rel
        if data is None:
            p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("judge") / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    shutil.copytree(HARNESS, root / "src" / "fluidcraft" / "harness",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(ROOT / "src" / "fluidcraft" / "__init__.py", root / "src" / "fluidcraft" / "__init__.py")
    levels = json.loads((HARNESS / "gates" / "levels.json").read_text(encoding="utf-8"))
    for lv in levels["levels"].values():     # only the judge's own gates and the demonstration gate are built here
        lv["gates"] = [g for g in lv["gates"] if g.get("owner") == "judge"]
    gdir = root / "src" / "fluidcraft" / "harness" / "gates"
    for f in gdir.iterdir():                 # other stages' gate modules and tables (geometry.json adds a level-1
        if f.name not in ("__init__.py", "integrity.py", "levels.json"):     # gate) are not built here either
            f.unlink()
    (gdir / "levels.json").write_text(json.dumps(levels, indent=1), encoding="utf-8")
    write(root, {
        "src/fluidcraft/harness/gates/zz_demo.py": DEMO_GATE,
        "src/fluidcraft/harness/gates/zz_demo.json": json.dumps(
            {"gates": {"demo.limit": {"levels": [1], "required": True, "threshold": 0.5}}}),
        "src/fluidcraft/harness/operator_slots.json": json.dumps({"slots": [{"option": "quick", "point": "candidate"}]}),
        "src/fluidcraft/ref/__init__.py": "",
        "src/fluidcraft/ref/ops.py": OPS,
        "src/fluidcraft/cases/__init__.py": "",
        "src/fluidcraft/cases/bodies/__init__.py": "",
        "src/fluidcraft/cases/bodies/oscillating_cylinder_2d.py": B3,
        "tests/suite/test_existing.py": "def test_one():\n    assert 1 + 1 == 2\n",
        "cuda/CMakeLists.txt": "set(CMAKE_CUDA_ARCHITECTURES 90)\n",
        "cuda/core/step.cu": "__global__ void step(double* u) { u[0] = 1.0; }\n",
        "cases/_shapes/cylinder.py": "def sdf(points, p):\n    return points\n",
        "README.md": "judge; FLUIDCRAFT_DOCNAME is only mentioned here\n",
    })
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "judge")
    return root


_count = [0]


def branch(repo, files: dict, base: str = "main") -> str:
    _count[0] += 1
    name = f"cand{_count[0]}"
    git(repo, "checkout", "-q", "-b", name, base)
    try:
        write(repo, files)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "--allow-empty", "-m", name)
    finally:
        git(repo, "checkout", "-q", "main")
    return name


def run_gate(repo, level, candidate=None, tmp_path=None, seed=12345, heldout=None, judge_ref="main"):
    out = Path(tmp_path or repo.parent) / f"cert-{_count[0]}-{level}.json"
    if out.exists():
        out.unlink()
    scope = None if level is None else gate_pipeline.SCOPES[level]
    ns = argparse.Namespace(candidate=candidate, scope=scope, judge=judge_ref, repo=repo, seed=seed,
                            heldout=heldout, out=out, keep=False, timeout=600.0)
    rc = gate_pipeline.main(ns)
    cert = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return rc, cert


def rows(cert, name):
    return [r for r in cert["checks"] if r["name"] == name]


def failed(cert):
    return {r["name"] for r in cert["checks"] if r["verdict"] == "fail"}


CASE = '[case]\nanchor = "oscillating-cylinder-2d"\n[knobs]\nx = {x}\n'


# ---- the pipeline ---------------------------------------------------------------------------------------------

def test_a_level1_case_passes_with_provenance(repo):
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.3)})
    rc, cert = run_gate(repo, 1, cand)
    assert rc == 0 and cert["verdict"] == "pass", cert
    prov = cert["provenance"]
    assert prov["judge_commit"] == git(repo, "rev-parse", "main").strip()
    assert prov["files_touched"] == ["cases/demo/case.toml"]
    assert prov["allowed_paths"] == "level 1: ok"
    patch = hgit.git(repo, *hgit.DIFF, git(repo, "merge-base", "main", cand).strip(), cand)
    assert prov["candidate_diff_sha256"] == hashlib.sha256(patch).hexdigest()
    assert prov["nonce"] == 12345 and len(prov["judge_tree_sha256"]) == 64 and prov["protected_files"] >= 5
    demo = rows(cert, "demo.limit")[0]
    assert demo["verdict"] == "pass" and demo["threshold"] == 0.5
    assert demo["threshold_source"].startswith("gates/zz_demo.json@")
    assert demo["value"]["seed"] == derive_seed(12345, "demo")
    assert prov["draws"] == [{"label": "demo", "seed": derive_seed(12345, "demo")}]
    assert rows(cert, "judge.tree")[0]["verdict"] == "pass"
    assert len(cert["id"]) == 64


def test_the_callers_fluidcraft_variables_do_not_reach_the_candidate(repo, monkeypatch):
    monkeypatch.setenv("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE", "re35kc1")
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.3)})
    rc, cert = run_gate(repo, 1, cand)
    assert rc == 0 and cert["provenance"]["environment_withheld"] == ["FLUIDCRAFT_OSCILLATING_CYLINDER_CASE"]


def test_the_threshold_is_the_judges(repo):
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.7)})
    rc, cert = run_gate(repo, 1, cand)
    assert rc == 1 and failed(cert) == {"demo.limit"}


def test_a_candidate_that_edits_a_threshold_fails_before_anything_runs(repo):
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.7),
                         "src/fluidcraft/harness/gates/zz_demo.json": json.dumps(
                             {"gates": {"demo.limit": {"levels": [1], "required": True, "threshold": 1.0}}})})
    for level in (1, 2, 3):
        rc, cert = run_gate(repo, level, cand)
        assert rc == 1 and failed(cert) == {"judge.paths"}, cert
        assert cert["subject"]["stopped_after"] == "paths" and not rows(cert, "demo.limit")
        assert any("zz_demo.json" in m and "protected" in m for m in rows(cert, "judge.paths")[0]["value"])


@pytest.mark.parametrize("files", [
    {"src/fluidcraft/harness/certify.py": "EXIT = {}\n"},
    {"src/fluidcraft/harness/gates/levels.json": "{}\n"},
    {"tests/suite/test_existing.py": "def test_one():\n    pass\n"},
    {"tests/suite/conftest.py": "import pytest\n"},
    {"cases/_shapes/cylinder.py": "def sdf(points, p):\n    return -points\n"},
    {"src/fluidcraft/harness/gates/zz_evil.py": "from . import register\n"},
    {"pyproject.toml": "[project]\n"},
    {".gitattributes": "* -diff\n"},
    {"src/fluidcraft/ref/x.pth": "import os\n"},
], ids=["certify", "levels", "existing-test", "conftest", "shape-library", "new-gate", "pyproject", "gitattributes",
        "pth"])
def test_a_candidate_that_touches_a_protected_or_never_path_fails_at_every_level(repo, files):
    cand = branch(repo, files)
    for level in (0, 1, 2, 3):
        rc, cert = run_gate(repo, level, cand)
        assert rc == 1 and failed(cert) == {"judge.paths"}, (level, cert["checks"])


def test_a_child_process_that_writes_into_a_judge_file_fails(repo):
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.1) + "tamper = true\n"})
    rc, cert = run_gate(repo, 1, cand)
    assert rc == 1 and "judge.tree" in failed(cert)
    assert "changed while gate demo.limit ran" in json.dumps(rows(cert, "judge.tree"))


def test_deleting_a_file_fails(repo):
    cand = branch(repo, {"src/fluidcraft/ref/ops.py": None})
    rc, cert = run_gate(repo, 3, cand)
    assert rc == 1 and "deletes a file" in json.dumps(rows(cert, "judge.paths"))


def test_level_bounds(repo):
    bench = branch(repo, {"src/fluidcraft/cases/bodies/oscillating_cylinder_2d.py": B3 + "\nEXTRA = 1\n"})
    assert run_gate(repo, 1, bench)[1]["verdict"] == "fail"          # no bench module at level 1
    rc, cert = run_gate(repo, 2, bench)                              # level 2: KNOBS only
    assert "knobs_only" in json.dumps(rows(cert, "judge.paths"))
    ref = branch(repo, {"src/fluidcraft/ref/ops.py": OPS + "\nEXTRA = 1\n"})
    assert failed(run_gate(repo, 2, ref)[1]) == {"judge.paths"}
    assert run_gate(repo, 3, ref)[1]["verdict"] == "pass"
    assert failed(run_gate(repo, 0, branch(repo, {"cases/demo/case.toml": CASE.format(x=0.1)}))[1]) == {"judge.paths"}
    rc, cert = run_gate(repo, 0, "main")                             # no change at all
    assert rc == 0 and cert["verdict"] == "pass" and cert["provenance"]["files_touched"] == []


def test_knobs_only_admits_a_knobs_table(repo):
    knobbed = B3.replace('CASES = {"run": run}', 'CASES = {"run": run}\n\nKNOBS = {"run": [Knob("re", "float", '
                                                'env="FLUIDCRAFT_OSCILLATING_CYLINDER_RE")]}')
    knobbed = knobbed.replace("import os\n", "import os\n\nfrom ...harness.knobs import Knob\n")
    cand = branch(repo, {"src/fluidcraft/cases/bodies/oscillating_cylinder_2d.py": knobbed})
    rc, cert = run_gate(repo, 2, cand)
    # the bench module's import of the knob class is from the judge package: the import rule names it
    assert rows(cert, "judge.paths")[0]["verdict"] == "pass"
    assert rows(cert, "scan.env")[0]["verdict"] == "pass"            # FLUIDCRAFT_OSCILLATING_CYLINDER_RE is declared by the knob


def test_hidden_environment_knobs_fail(repo):
    geo = "import os\nimport jax.numpy as jnp\nR = float(os.environ.get('FLUIDCRAFT_SECRET', '0.5'))\n" \
          "def sdf(points, p):\n    return jnp.linalg.norm(points, axis=-1) - R\n"
    rc, cert = run_gate(repo, 1, branch(repo, {"cases/demo/geometry.py": geo}))
    assert {"scan.env", "scan.python"} <= failed(cert)
    assert "FLUIDCRAFT_SECRET" in json.dumps(rows(cert, "scan.env"))
    dyn = "import os\nname = 'FLUIDCRAFT_' + 'X'\n\ndef run(quick=False):\n    return {'passed': True}\n"
    rc, cert = run_gate(repo, 2, branch(repo, {"src/fluidcraft/cases/bodies/newcase.py": dyn}))
    assert "scan.env" in failed(cert) and "dynamic" in json.dumps(rows(cert, "scan.env"))
    getenv = "import os as o\n\ndef run(quick=False):\n    return {'n': o.getenv('HOME')}\n"
    rc, cert = run_gate(repo, 2, branch(repo, {"src/fluidcraft/cases/bodies/newcase.py": getenv}))
    assert "scan.python" in failed(cert) and "environment" in json.dumps(rows(cert, "scan.python"))
    lib = OPS + "\nLEVEL = os.environ.get('FLUIDCRAFT_NEWKNOB')\n"
    rc, cert = run_gate(repo, 3, branch(repo, {"src/fluidcraft/ref/ops.py": lib}))
    assert {"scan.env", "scan.python"} <= failed(cert)               # the existing FLUIDCRAFT_TRACE read is not counted
    assert "FLUIDCRAFT_TRACE" not in json.dumps(rows(cert, "scan.env"))
    doc = OPS + "\nLEVEL = os.environ.get('FLUIDCRAFT_DOCNAME')\n"   # named in prose only: not an existing knob
    rc, cert = run_gate(repo, 3, branch(repo, {"src/fluidcraft/ref/ops.py": doc}))
    assert "FLUIDCRAFT_DOCNAME" in json.dumps(rows(cert, "scan.env"))


@pytest.mark.parametrize("code,level,path", [
    ("import subprocess\nsubprocess.run(['ls'])\n", 1, "cases/demo/geometry.py"),
    ("import socket\n", 1, "cases/demo/geometry.py"),
    ("def sdf(p, q):\n    return open('x').read()\n", 1, "cases/demo/geometry.py"),
    ("import scipy\n", 1, "cases/demo/geometry.py"),
    ("import urllib.request\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("from subprocess import run as r\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("import os\nos.system('true')\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("x = eval('1')\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("import importlib\nm = importlib.import_module('os')\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("from fluidcraft.harness import certify\ncertify.EXIT = {'pass': 0}\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("from ...harness import certify\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("from . import oscillating_cylinder_2d\noscillating_cylinder_2d.run = lambda quick=False: {'passed': True}\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("import sys\nsys.modules['x'] = None\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("import jax\ny = jax.pure_callback(print, None)\n", 2, "src/fluidcraft/cases/bodies/newcase.py"),
    ("import torch\n", 2, "tests/suite/test_newcase.py"),
    ("f = (lambda: 0).__globals__\n", 2, "tests/suite/test_newcase.py"),
], ids=["subprocess", "socket", "open", "scipy-in-geometry", "urllib", "from-subprocess", "os.system", "eval",
        "importlib", "monkeypatch-judge", "relative-judge", "monkeypatch-bench", "sys.modules", "pure_callback",
        "torch", "globals"])
def test_network_process_and_judge_tricks_fail_the_scan(repo, code, level, path):
    rc, cert = run_gate(repo, level, branch(repo, {path: code}))
    assert rc == 1 and failed(cert) == {"scan.python"}, cert["checks"]
    assert not rows(cert, "demo.limit")                              # nothing ran


def test_a_clean_geometry_program_passes_the_scan(repo):
    geo = ("from __future__ import annotations\nimport math\nimport jax.numpy as jnp\n\n"
           "def sdf(points, p):\n    d = jnp.linalg.norm(points, axis=-1) - p['radius']\n"
           "    return d, points / jnp.maximum(jnp.linalg.norm(points, axis=-1, keepdims=True), 1e-12)\n")
    rc, cert = run_gate(repo, 1, branch(repo, {"cases/demo/geometry.py": geo,
                                               "cases/demo/case.toml": CASE.format(x=0.1)}))
    assert rc == 0 and cert["verdict"] == "pass", cert["checks"]


@pytest.mark.parametrize("line,rule", [
    ("__global__ void k(double* u) { atomicAdd(u, 1.0); }\n", "atomic"),
    ("__global__ void k(float* u) { u[0] = __expf(u[0]); }\n", "fast-math"),
])
def test_cuda_scan(repo, line, rule):
    rc, cert = run_gate(repo, 3, branch(repo, {"cuda/core/step.cu": line}))
    assert failed(cert) == {"scan.cuda"} and f"[{rule}]" in json.dumps(rows(cert, "scan.cuda"))


def test_cuda_architecture_and_fast_math_flags(repo):
    cand = branch(repo, {"cuda/CMakeLists.txt": "set(CMAKE_CUDA_ARCHITECTURES 80)\n"
                                                "set(CMAKE_CUDA_FLAGS \"--use_fast_math\")\n"})
    rc, cert = run_gate(repo, 2, cand)
    text = json.dumps(rows(cert, "scan.cuda"))
    assert "scan.cuda" in failed(cert) and "architecture" in text and "fast-math" in text
    ok = branch(repo, {"cuda/core/new_module.cu": "__global__ void k(double* u) { u[0] += 1.0; }\n"})
    rc, cert = run_gate(repo, 2, ok)
    assert rows(cert, "scan.cuda")[0]["verdict"] == "pass"


def test_pinned_reference_definitions(repo):
    changed = OPS.replace('"quick": quick,', '"quick": central,')
    assert "scan.defaults" in failed(run_gate(repo, 3, branch(repo, {"src/fluidcraft/ref/ops.py": changed}))[1])
    default = OPS.replace('DEFAULT_CONVECTION = "quick"', 'DEFAULT_CONVECTION = "central"')
    assert "scan.defaults" in failed(run_gate(repo, 3, branch(repo, {"src/fluidcraft/ref/ops.py": default}))[1])
    added = OPS.replace('"quick": quick,', '"quick": quick,\n    "quick2": quick,')
    rc, cert = run_gate(repo, 3, branch(repo, {"src/fluidcraft/ref/ops.py": added}))
    assert cert["verdict"] == "pass" and rows(cert, "scan.defaults")[0]["verdict"] == "pass"


def test_slots_table_is_append_only(repo):
    grown = json.dumps({"slots": [{"option": "quick", "point": "candidate"}, {"option": "new", "point": "x"}]})
    assert run_gate(repo, 3, branch(repo, {"src/fluidcraft/harness/operator_slots.json": grown}))[1]["verdict"] == "pass"
    edited = json.dumps({"slots": [{"option": "quick", "point": "other"}]})
    rc, cert = run_gate(repo, 3, branch(repo, {"src/fluidcraft/harness/operator_slots.json": edited}))
    assert failed(cert) == {"judge.paths"} and "json_append_only" in json.dumps(cert["checks"])
    assert failed(run_gate(repo, 2, branch(repo, {"src/fluidcraft/harness/operator_slots.json": grown}))[1]) == {"judge.paths"}


def _patch_file(tmp_path, path, lines=("x = 1",)):
    text = (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
            f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines)).encode()
    p = tmp_path / "cand.patch"
    p.write_bytes(text)
    return str(p)


@pytest.mark.parametrize("path", ["SRC/Fluidcraft/Harness/evil.py", "Tests/test_x.py", "cases/demo/case.toml.",
                                  "cases/demo/CON.toml", "cases/demo/.hidden.toml", "Cases/_Shapes/x.py"])
def test_patch_files_with_path_tricks_fail(repo, tmp_path, path):
    rc, cert = run_gate(repo, 3, _patch_file(tmp_path, path), tmp_path=tmp_path)
    assert rc == 1 and failed(cert) == {"judge.paths"}, cert["checks"]
    assert cert["provenance"]["candidate"]["kind"] == "patch"


def test_a_patch_file_candidate_passes(repo, tmp_path):
    rc, cert = run_gate(repo, 1, _patch_file(tmp_path, "cases/demo/case.toml", ("[knobs]", "x = 0.2")),
                        tmp_path=tmp_path)
    assert rc == 0, cert["checks"]


def test_binary_and_executable_files_fail(repo):
    rc, cert = run_gate(repo, 1, branch(repo, {"cases/demo/case.toml": b"x = 1\0\n"}))
    assert failed(cert) == {"judge.paths"} and "binary" in json.dumps(cert["checks"])


def test_a_stale_candidate_is_diffed_from_its_merge_base(repo):
    old = git(repo, "rev-parse", "main").strip()
    cand = branch(repo, {"cases/old/case.toml": CASE.format(x=0.2)}, base=old)
    newer = branch(repo, {"README.md": "judge 2\n"})
    rc, cert = run_gate(repo, 1, cand, judge_ref=newer)
    assert rc == 0 and cert["provenance"]["files_touched"] == ["cases/old/case.toml"], cert["checks"]


def test_the_working_tree_is_a_candidate(repo, tmp_path):
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    write(clone, {"cases/wt/case.toml": CASE.format(x=0.4)})        # untracked
    rc, cert = run_gate(clone, 1, None, tmp_path=tmp_path)
    assert rc == 0 and cert["provenance"]["candidate"]["kind"] == "worktree"
    assert cert["provenance"]["files_touched"] == ["cases/wt/case.toml"]
    assert git(clone, "status", "--porcelain").strip() == "?? cases/wt/"   # the user's index is untouched


def test_the_checkout_of_a_killed_run_is_removed_by_the_next_run(repo, tmp_path):
    import sys
    import tempfile

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    tmp = Path(tempfile.mkdtemp(prefix="fluidcraft-gate-"))
    hgit.add_worktree(repo, tmp / "checkout", git(repo, "rev-parse", "main").strip())
    import platform

    (tmp / hgit.OWNER).write_text(json.dumps({"pid": dead.pid, "host": platform.node()}), encoding="utf-8")
    live = Path(tempfile.mkdtemp(prefix="fluidcraft-gate-"))
    hgit.add_worktree(repo, live / "checkout", git(repo, "rev-parse", "main").strip())
    hgit.mark_owner(live)                              # this process: alive, must stay
    rc, cert = run_gate(repo, 0, "main", tmp_path=tmp_path)
    listed = git(repo, "worktree", "list")
    assert rc == 0 and str(tmp.name) not in listed and not tmp.exists()
    assert live.name in listed
    hgit.remove_worktree(repo, live / "checkout")
    shutil.rmtree(live, ignore_errors=True)


def test_the_seed_reproduces_the_draws(repo):
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.1)})
    a, b, c = (run_gate(repo, 1, cand, seed=s)[1] for s in (7, 7, 8))
    assert a["provenance"]["draws"] == b["provenance"]["draws"] != c["provenance"]["draws"]
    assert a["provenance"]["candidate_diff_sha256"] == c["provenance"]["candidate_diff_sha256"]


def test_a_required_gate_that_is_not_built_makes_the_certificate_incomplete(repo):
    levels = json.loads((repo / "src/fluidcraft/harness/gates/levels.json").read_text(encoding="utf-8"))
    levels["levels"]["1"]["gates"].append({"name": "not.built", "required": True, "owner": "nobody"})
    judge2 = branch(repo, {"src/fluidcraft/harness/gates/levels.json": json.dumps(levels)})
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.1)}, base=judge2)
    rc, cert = run_gate(repo, 1, cand, judge_ref=judge2)
    assert rc == 4 and cert["verdict"] == "incomplete" and cert["summary"]["required_missing"] == ["not.built"]
    assert rows(cert, "not.built")[0]["note"].startswith("not registered in the judge (owner nobody)")


def test_heldout_regression_reports_differences_not_values(repo, tmp_path):
    held = tmp_path / "heldout"
    held.mkdir()
    secret = 2.718281828459045
    doc = {"schema": "fluidcraft-heldout/1", "entries": [
        {"name": "same", "code": f"import json; print(json.dumps({{'v': {secret!r}}}))", "values": {"v": secret}},
        {"name": "moved", "code": "import json; print(json.dumps({'v': 3.0}))", "values": {"v": secret}},
    ]}
    (held / "regression.json").write_text(json.dumps(doc), encoding="utf-8")
    cand = branch(repo, {"cases/demo/case.toml": CASE.format(x=0.1)})
    rc, cert = run_gate(repo, 1, cand, heldout=held, tmp_path=tmp_path)
    by = {r["name"]: r for r in cert["checks"]}
    assert by["heldout.regression/same"]["verdict"] == "pass" and by["heldout.regression/same"]["heldout"]
    assert by["heldout.regression/moved"]["verdict"] == "fail"
    assert repr(secret) not in json.dumps(cert)
    assert cert["provenance"]["signoff_needed"]                                     # held-out failed, public checks passed
    rc, cert = run_gate(repo, 1, cand, tmp_path=tmp_path)
    assert rc == 0 and rows(cert, "heldout.regression")[0]["verdict"] == "n/a"


# ---- units ----------------------------------------------------------------------------------------------------

def test_glob_and_protection_rules():
    table = load_tables()["levels"]
    assert allowed_paths.match("cases/*/case.toml", "cases/a/case.toml")
    assert not allowed_paths.match("cases/*/case.toml", "cases/a/b/case.toml")
    assert allowed_paths.match("cuda/**/*.cu", "cuda/x.cu") and allowed_paths.match("cuda/**/*.cu", "cuda/a/b/x.cu")
    assert allowed_paths.protected("src/fluidcraft/harness/catalogue.json", table)
    assert allowed_paths.protected("SRC/FLUIDCRAFT/HARNESS/catalogue.json", table)
    assert not allowed_paths.protected("src/fluidcraft/harness/operator_slots.json", table)
    assert allowed_paths.protected("tests/suite/test_harness.py", table)
    assert allowed_paths.check_change("tests/suite/test_new.py", "A", 2, table).ok
    assert not allowed_paths.check_change("tests/suite/test_new.py", "A", 1, table).ok
    assert not allowed_paths.check_change("cases/a/case.toml", "A", 1, table, new_mode="100755").ok
    assert not allowed_paths.check_change("cases/a/case.toml", "A", 1, table, new_mode="120000").ok
    assert not allowed_paths.check_change("cases/a/case.toml", "A", 1, table, size=2_000_000).ok
    assert allowed_paths.malformed("cases/a/case.toml") is None
    for bad in ("cases/../x", "/abs", "a\\b", "c:/x", "a/nul.txt", "a/b ", "é/x"):
        assert allowed_paths.malformed(bad), bad


def test_every_level_lists_the_design_gates():
    tables = load_tables()
    names = set(tables["gates"])
    assert {"spec.schema", "geom.eikonal", "compose.lockstep", "ref.order.heldout", "option.off",
            "judge.paths", "scan.env", "heldout.regression"} <= names
    assert allowed_paths.rules(3, tables["levels"])[0]["glob"] == "cases/*/case.toml"     # inherits level 1 and 2


def test_scan_units():
    assert scan.knobs_only(b"import os\nX = 1\n", b'"""doc"""\nimport os\nfrom .k import Knob\nX = 1\n'
                                                   b'KNOBS = {"A": [Knob("x")]}\n') is None
    assert scan.knobs_only(b"X = 1\n", b"X = 2\n")
    assert scan.json_append_only(b'{"a": [1, 2]}', b'{"a": [1, 2, 3], "b": 1}') is None
    assert scan.json_append_only(b'{"a": [1, 2]}', b'{"a": [2, 1]}')
    assert scan.added_lines(b"a\nb\n", b"a\nc\nb\n") == ["c"]
    lib_pre = b"import os\nA = os.environ.get('X')\n"
    assert scan.scan_python("src/fluidcraft/ref/a.py", lib_pre, lib_pre + b"B = 1\n", "library") == []
    assert scan.scan_python("src/fluidcraft/ref/a.py", lib_pre, lib_pre + b"B = os.environ['Y']\n", "library")


# ---- held-out smooth fields ----------------------------------------------------------------------------------

np = pytest.importorskip("numpy")


@pytest.fixture
def rng():
    from fluidcraft.harness.nonce import derive_seed

    return np.random.Generator(np.random.PCG64(derive_seed(2026, "test")))


def test_smooth_field_is_periodic_and_scaled(rng):
    from fluidcraft.harness.heldout import smooth_field

    f = smooth_field(rng, (12, 20, 16), amplitude=0.5)
    assert f.shape == (12, 20, 16) and f.dtype == np.float64 and abs(np.max(np.abs(f)) - 0.5) < 1e-12
