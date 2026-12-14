"""Findings of the pre-merge review of the agent-trial fixes, each checked here:

1. certify's ``out`` may not overwrite a file the server keeps in the job's folder, nor write into another job's
   folder; outside a git repository a path is refused with the right reason;
2. the level-3 gate keeps the pipeline's outcome per context also when the child times out or cannot start (the
   other gates do not rerun it), and a later context never reads an earlier one's report;
3. the geometry gates find a relative ``geometry.py`` when ``reference_length = "body"`` scales the box, and a
   program without ``LENGTH`` is refused there and in the run;
4. the quick regression runs do not fail a case that cannot show which scheme it used (no operator taken from the
   reference registry, or a scheme knob of its own); they record that the option was not exercised there;
8. the scaled layout's own shape function is scaled with it."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fluidcraft.agent import commands, tools
from fluidcraft.agent.jobs import JOB_FOLDER

ROOT = Path(__file__).resolve().parents[2]
SPHERE = ROOT / "src" / "fluidcraft" / "geometry" / "shapes" / "sphere3d.py"


# ---------------------------------------------------------------------------- 1. certify out

def _box(tmp_path, root=ROOT):
    return tools.Toolbox(root=root, workdir=tmp_path / "jobs", level=1)


def _capture(box, monkeypatch):
    seen = []
    monkeypatch.setattr(commands, "has_flag", lambda cmd, flag: True)
    monkeypatch.setattr(box.jobs, "submit", lambda tool, argv, args, shown: seen.append(list(argv)) or {"id": "x"})
    monkeypatch.setattr(box.jobs, "wait", lambda *a, **k: None)
    monkeypatch.setattr(box.jobs, "output", lambda *a, **k: {})
    return seen


def test_out_may_not_take_the_job_folders_own_files(tmp_path, monkeypatch):
    box = _box(tmp_path)
    seen = _capture(box, monkeypatch)
    for name in ("report.json", "result.json", "exit.json", "pid.json", "job.json", "stdout.txt", "stderr.txt",
                 "cancel", "Report.JSON"):
        with pytest.raises(ValueError, match="keeps in the job's folder"):
            box.certify("taylor_green_abc.run", out=name)
    assert seen == []
    box.certify("taylor_green_abc.run", out="certificate.json")
    assert seen[-1][seen[-1].index("--out") + 1] == f"{JOB_FOLDER}/certificate.json"


def test_out_may_not_write_into_the_job_folders(tmp_path, monkeypatch):
    box = _box(tmp_path)
    seen = _capture(box, monkeypatch)
    for out in (str(box.jobs.workdir / "job-0001-certify" / "result.json"), str(box.jobs.workdir / "x.json")):
        with pytest.raises(ValueError, match="job folders"):
            box.certify("taylor_green_abc.run", out=out)
    assert seen == []


def test_out_outside_a_git_repository_says_so(tmp_path, monkeypatch):
    plain = tmp_path / "release"
    plain.mkdir()
    box = _box(tmp_path, root=plain)
    monkeypatch.setattr(box, "_ignored", lambda p: None)      # what a folder outside any git work tree gives
    _capture(box, monkeypatch)
    with pytest.raises(ValueError, match="not a git repository"):
        box.certify("taylor_green_abc.run", out="runs/c.json")


def test_ignored_is_none_outside_a_git_work_tree(tmp_path):
    plain = tmp_path / "release"
    plain.mkdir()
    probe = subprocess.run(["git", "-C", str(plain), "rev-parse", "--is-inside-work-tree"], capture_output=True)
    if probe.returncode == 0:
        pytest.skip("the temporary folder lies inside a git work tree here")
    assert _box(tmp_path, root=plain)._ignored(plain / "x.json") is None


# ---------------------------------------------------------------------------- 2. the level-3 report cache

class _Ctx:
    def __init__(self, root, behaviour):
        self.root, self.nonce, self.calls, self.behaviour = root, 1, 0, behaviour

    def touched(self, glob):
        return ["cases/op/criteria.json"]

    def python(self, code, timeout=None, args=()):
        self.calls += 1
        return self.behaviour()


def test_a_timed_out_pipeline_is_cached_as_an_error(tmp_path):
    from fluidcraft.harness.gates import operators

    def timeout():
        raise subprocess.TimeoutExpired(["python"], 5)

    ctx = _Ctx(tmp_path, timeout)
    first, again = operators._report(ctx), operators._report(ctx)
    assert "did not finish within 5" in first["error"] and again is first and ctx.calls == 1

    def missing():
        raise FileNotFoundError("python")

    ctx2 = _Ctx(tmp_path, missing)
    assert "could not start" in operators._report(ctx2)["error"] and operators._report(ctx2) and ctx2.calls == 1


def test_a_later_context_with_a_reused_id_runs_its_own_pipeline(tmp_path):
    from fluidcraft.harness.gates import operators

    ok = subprocess.CompletedProcess([], 0, stdout=operators.MARK + json.dumps({"checks": [], "n": 1}) + "\n", stderr="")
    first = _Ctx(tmp_path, lambda: ok)
    assert operators._report(first)["n"] == 1
    stale = (object(), {"checks": [], "n": "stale"})
    second = _Ctx(tmp_path, lambda: ok)
    operators._REPORTS[id(second)] = stale                    # what an earlier context with the same id would have left
    assert operators._report(second)["n"] == 1 and second.calls == 1


# ---------------------------------------------------------------------------- 3. relative geometry.py, body length

def _case(tmp_path, program_text, name="c"):
    folder = tmp_path / "cases" / name
    folder.mkdir(parents=True)
    (folder / "geometry.py").write_text(program_text, encoding="utf-8")
    toml = folder / "case.toml"
    toml.write_text('[case]\nanchor = "sphere-re100-3d"\nlevel = 1\n\n[knobs]\nreference_length = "body"\n\n'
                    '[geometry]\nprogram = "geometry.py"\nparams = { diameter = 1.15 }\n', encoding="utf-8")
    return toml


def test_a_relative_geometry_program_with_the_body_length(tmp_path, monkeypatch):
    from fluidcraft.geometry import gates

    toml = _case(tmp_path, SPHERE.read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)                        # not the case's folder
    r = gates.check_toml(str(toml), quick=True, nonce="00" * 8)
    rows = {c["name"]: c for c in r["checks"]}
    assert rows["geom.clearance"]["verdict"] == "pass", rows["geom.clearance"]
    assert r["grid"]["h"] == pytest.approx(1.15 / 8)


def test_the_body_length_needs_a_program_with_length(tmp_path, monkeypatch):
    from fluidcraft.cases.flows import sphere_3d
    from fluidcraft.geometry import gates

    text = "\n".join(ln for ln in SPHERE.read_text(encoding="utf-8").splitlines() if not ln.startswith("LENGTH"))
    toml = _case(tmp_path, text + "\n", name="n")
    with pytest.raises(ValueError, match="LENGTH"):
        gates.check_toml(str(toml), quick=True, nonce="00" * 8)
    spec = {"reference_length": "body", "geometry": {"program": str(toml.parent / "geometry.py"),
                                                     "params": {"diameter": 1.15}}}
    with pytest.raises(ValueError, match="LENGTH"):
        sphere_3d.run(quick=True, spec=spec)


# ---------------------------------------------------------------------------- 4. regression runs not exercised

def test_runs_that_cannot_show_their_scheme_are_recorded_not_failed(tmp_path, monkeypatch):
    from fluidcraft import cli
    from fluidcraft.harness import report_checks
    from fluidcraft.harness.operators import gates as op
    from fluidcraft.ref import ops

    def device_path(quick=False):                      # takes no operator from the reference registry
        return {}

    def own_knob(quick=False):                         # a scheme knob of its own, stated in the report
        ops.convection("central")
        return {"convection": "central"}

    def other_scheme(quick=False):                     # builds another scheme while the option is set: wrong
        ops.convection("central")
        return {}

    cases = {"fake.D": device_path, "fake.K": own_knob, "fake.W": other_scheme}
    monkeypatch.setattr(cli, "discover_tables", lambda: {})
    monkeypatch.setattr(cli, "discover_cases", lambda: cases)
    monkeypatch.setattr(cli, "_harness_case", lambda case, tables, registry: (case, None))

    def run_case(run, key, quick, entry):
        rep = run(quick=quick)
        out = {"verdict": "pass", "checks": [], "report_sha256": "-", "convection_default": ops.convection_name()}
        if isinstance(rep.get("convection"), str):
            out["convection"] = rep["convection"]
        return out

    monkeypatch.setattr(report_checks, "run_case", run_case)
    name = "rev"
    op.init(tmp_path, name, "convection", "weno3", draft=True)
    path = tmp_path / "cases" / name / "criteria.json"
    crit = json.loads(path.read_text(encoding="utf-8"))
    crit["regression"] = {"quick": list(cases), "full": []}
    path.write_text(json.dumps(crit), encoding="utf-8")
    rows = {r["name"]: r for r in op.gate_regress_catalogue(op.Context(tmp_path, name, 1, regress="quick"))}
    d, k, w = (rows[f"regress.catalogue.quick.fake.{c}"] for c in "DKW")
    assert d["verdict"] == "pass" and d["value"]["option_exercised"] is False and "not exercised" in d["note"]
    assert k["verdict"] == "pass" and k["value"]["option_exercised"] is False and "own scheme" in k["note"]
    assert w["verdict"] == "fail" and "on run built" in w["note"]


def test_a_full_size_report_without_a_scheme_says_why(tmp_path):
    from fluidcraft.harness.operators import gates as op

    name = "rev2"
    op.init(tmp_path, name, "convection", "weno3", draft=True)
    path = tmp_path / "cases" / name / "criteria.json"
    crit = json.loads(path.read_text(encoding="utf-8"))
    crit["regression"] = {"quick": [], "full": [{"case": "cylinder_re100_2d.run", "path": "st", "range": [0.1, 0.2], "run": ""}]}
    path.write_text(json.dumps(crit), encoding="utf-8")
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"st": 0.15}), encoding="utf-8")
    (r,) = op.gate_regress_catalogue(op.Context(tmp_path, name, 1, regress_reports={"cylinder_re100_2d.run": str(f)},
                                                regress="full"))
    assert r["verdict"] == "fail" and "states no scheme" in r["note"]


# ---------------------------------------------------------------------------- 8. the scaled shape function

def test_the_scaled_layout_scales_its_own_shape_function():
    from fluidcraft.geometry import case_geometry

    (plain,) = case_geometry._b22_layouts(True)[:1]
    (big,) = case_geometry._b22_layouts(True, unit=1.15)[:1]
    pts = [(label, p) for label, p in big.points()][-1][1]
    d_big, _ = big.original(pts)
    d_plain, _ = plain.original(tuple(np.asarray(p) / 1.15 for p in pts))
    assert np.allclose(np.asarray(d_big), 1.15 * np.asarray(d_plain))
