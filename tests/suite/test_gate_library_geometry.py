"""The geometry gates of ``fluidcraft gate --scope spec`` on a case.toml that names a library shape.

A candidate that only adds ``cases/<name>/case.toml`` with ``[geometry] program = "sphere3d"`` and changed ``params``
gets the same geometry gates as a candidate with its own ``geometry.py``: a sphere 15% larger than B22's fails
``geom.clearance`` (as ``fluidcraft geometry check`` reports for the same file), the level-1 example with a sphere
10% larger passes, and a case.toml without a ``[geometry]`` table gets geometry rows that do not apply (neither a
pass nor a missing required gate). The judge is a small git repository holding this tree's ``fluidcraft`` package
with the level-1 gates cut down to the judge's own and the geometry gates (the run and bit-for-bit gates are
covered elsewhere and take minutes on a CPU).
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("jax")

from fluidcraft.harness import gate_pipeline  # noqa: E402
from fluidcraft.harness.gates import load_tables  # noqa: E402
from fluidcraft.harness.allowed_paths import match_any  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "src" / "fluidcraft"

SPHERE = '[case]\nanchor = "sphere-re100-3d"\nbench = "sphere_3d.run"\nlevel = 1\n\n[geometry]\nprogram = "sphere3d"\n' \
         'params = {{ diameter = {d} }}\n'


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "user.name=test",
                        "-c", "user.email=gate-test", *args], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout.decode()


def test_the_geometry_gates_apply_to_a_case_toml_and_to_a_geometry_program():
    gates = load_tables()["gates"]
    names = [n for n in gates if n.startswith("geom.") and 1 in gates[n]["levels"]]
    assert {"geom.trace", "geom.eikonal", "geom.normal", "geom.thickness", "geom.clearance",
            "geom.closed", "geom.volume"} <= set(names)
    for n in names:
        assert match_any(gates[n]["when"], "cases/v/case.toml"), n
        assert match_any(gates[n]["when"], "cases/v/geometry.py"), n
        assert not match_any(gates[n]["when"], "cases/v/README.md"), n
    assert match_any("cases/*/case.toml", "cases/v/case.toml")          # a single glob still works


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("judge-geom") / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    shutil.copytree(PKG, root / "src" / "fluidcraft", ignore=shutil.ignore_patterns("__pycache__", "*.pyc",
                                                                                    "*.so", "*.pyd"))
    gdir = root / "src" / "fluidcraft" / "harness" / "gates"
    levels = json.loads((gdir / "levels.json").read_text(encoding="utf-8"))
    for lv in levels["levels"].values():    # the judge's own gates and the geometry gates only
        lv["gates"] = [g for g in lv["gates"] if g.get("owner") == "judge" or g["name"].startswith("geom.")]
    (gdir / "levels.json").write_text(json.dumps(levels, indent=1), encoding="utf-8")
    for f in gdir.iterdir():
        if f.name not in ("__init__.py", "integrity.py", "geometry.py", "levels.json", "geometry.json"):
            f.unlink()
    (root / "README.md").write_text("judge\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "judge")
    return root


def run_gate(repo, tmp_path, name, files):
    git(repo, "checkout", "-q", "-b", name, "main")
    try:
        for rel, text in files.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", name)
    finally:
        git(repo, "checkout", "-q", "main")
    out = tmp_path / f"{name}.json"
    ns = argparse.Namespace(candidate=name, scope="spec", judge="main", repo=repo, seed=7, heldout=None, out=out,
                            keep=False, timeout=600.0)
    rc = gate_pipeline.main(ns)
    return rc, json.loads(out.read_text(encoding="utf-8"))


def geom_rows(cert):
    return {r["name"]: r for r in cert["checks"] if r["name"].startswith("geom.")}


def test_a_library_sphere_too_large_for_the_box_fails_clearance(repo, tmp_path):
    rc, cert = run_gate(repo, tmp_path, "sphere115", {"cases/sphere-115/case.toml": SPHERE.format(d=1.15)})
    rows = geom_rows(cert)
    assert rc == 1 and cert["verdict"] == "fail", cert["summary"]
    assert rows["geom.clearance"]["verdict"] == "fail"
    for name in ("geom.trace", "geom.eikonal", "geom.normal", "geom.thickness", "geom.closed"):
        assert rows[name]["verdict"] == "pass", (name, rows[name])


def test_the_level1_sphere_example_passes_every_geometry_gate(repo, tmp_path):
    text = (ROOT / "cases" / "sphere-larger" / "case.toml").read_text(encoding="utf-8")
    rc, cert = run_gate(repo, tmp_path, "sphere110", {"cases/sphere-larger/case.toml": text})
    rows = geom_rows(cert)
    assert rc == 0 and cert["verdict"] == "pass", cert["summary"]
    assert {n for n, r in rows.items() if r["verdict"] == "pass"} >= {
        "geom.trace", "geom.eikonal", "geom.normal", "geom.thickness", "geom.clearance", "geom.closed"}
    assert all(r.get("applies") is not False for r in rows.values())


def test_a_case_toml_without_geometry_gets_rows_that_do_not_apply(repo, tmp_path):
    text = (ROOT / "cases" / "oscillating-cylinder-re35" / "case.toml").read_text(encoding="utf-8")
    rc, cert = run_gate(repo, tmp_path, "cyl", {"cases/oscillating-cylinder-re35/case.toml": text})
    rows = geom_rows(cert)
    assert rc == 0 and cert["verdict"] == "pass", cert["summary"]
    assert cert["summary"]["required_missing"] == []
    assert len(rows) == 7
    for name, r in rows.items():
        assert r["verdict"] == "n/a" and r["applies"] is False and r["counts"] is False, (name, r)
        assert "no [geometry] table" in r["note"]
