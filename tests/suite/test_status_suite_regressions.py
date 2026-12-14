"""The pre-merge review of l12 (option.off launched by the operator gate, status pages, plan): one test per
finding."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fluidcraft.agent import status_page
from fluidcraft.agent.jobs import Jobs
from fluidcraft.harness.operators import gates as op
from fluidcraft.harness import plan
from fluidcraft.harness.operators import suite
from fluidcraft.harness.gates import operators


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _repo(tmp_path):
    """A git repository with a frozen operator change, three test files (one skip, one that checks the shard's
    PYTHONPATH) and the judge commit on main."""
    root = tmp_path / "repo"
    (root / "tests" / "suite").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "tests" / "suite" / "test_one.py").write_text("def test_a():\n    assert 1\n\ndef test_b():\n    assert 2\n",
                                                encoding="utf-8")
    (root / "tests" / "suite" / "test_two.py").write_text(
        "import pytest\n\ndef test_c():\n    assert 3\n\ndef test_d():\n    pytest.skip('no device here')\n",
        encoding="utf-8")
    (root / "tests" / "suite" / "test_three.py").write_text(
        "import os\n\ndef test_e():\n    first = os.environ['PYTHONPATH'].split(os.pathsep)[0]\n"
        "    assert os.path.basename(first) == 'src'\n", encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "main", str(root))
    _git(root, "config", "user.email", "t@localhost")
    _git(root, "config", "user.name", "t")
    op.init(root, "demo-scheme", "convection", "quick")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "judge")
    return root


def _ctx(root, run, skipped=1):
    ctx = op.Context(root, "demo-scheme", 1, suite_run=run, judge_commit="main")
    ctx.criteria["option_off"]["baseline_skipped"] = skipped
    return ctx


def test_1_and_6_a_sharded_run_counts_each_skip_once_and_sees_the_tree(tmp_path):
    root = _repo(tmp_path)
    summ = suite.run(root, tmp_path / "run", gpus=["0", "1"])
    assert summ["counts"] == {"passed": 4, "skipped": 1}              # test_three: PYTHONPATH starts at src
    text = (tmp_path / "run" / "pytest.txt").read_text(encoding="utf-8")
    assert sum(1 for ln in text.splitlines() if ln.startswith("SKIPPED [")) == 1
    rows = {r["name"]: r for r in op.gate_option_off(_ctx(root, tmp_path / "run"))}
    assert rows["option.off.skipped"]["verdict"] == "pass", rows["option.off.skipped"]
    assert rows["option.off.present"]["verdict"] == "pass" and rows["option.off.failed"]["verdict"] == "pass"


def test_2_skip_reasons_match_paths_and_the_option_as_a_word(tmp_path):
    root = _repo(tmp_path)
    run = tmp_path / "run"
    suite.run(root, run, gpus=["0"])
    # a change to a module whose stem appears in an unrelated skip ("gate" in test_gate_l3.py) causes nothing
    (root / "src" / "gate.py").write_text("X = 1\n", encoding="utf-8")
    text = (run / "pytest.txt").read_text(encoding="utf-8")
    (run / "pytest.txt").write_text(text.replace("tests/suite/test_two.py:6: no device here",
                                                 "tests/suite/test_gate_l3.py:6: no device for the gate here")
                                    .replace("tests" + chr(92) + "suite" + chr(92) + "test_two.py:6: no device here",
                                             "tests/suite/test_gate_l3.py:6: no device for the gate here"),
                                    encoding="utf-8")
    rows = {r["name"]: r for r in op.gate_option_off(_ctx(root, run))}
    assert rows["option.off.skip_reasons"]["verdict"] == "pass", rows["option.off.skip_reasons"]
    # a skip in a test file the change touches, or a reason naming the option as a word, is caused by the change
    ctx = _ctx(root, run)
    (run / "pytest.txt").write_text(text.replace("no device here", f"{ctx.option} is not built here"),
                                    encoding="utf-8")
    rows = {r["name"]: r for r in op.gate_option_off(_ctx(root, run))}
    assert rows["option.off.skip_reasons"]["verdict"] == "fail"


def test_3_the_level_3_child_passes_the_judge_commit():
    code = operators.child_code("/r", "x", 1, None, judge_commit="abc123")
    assert "judge_commit='abc123'" in code


def test_4_a_broken_collection_is_no_judge_list(tmp_path):
    (tmp_path / "tests" / "suite").mkdir(parents=True)
    (tmp_path / "tests" / "suite" / "test_bad.py").write_text("import not_a_module_anywhere\n", encoding="utf-8")
    ids, why = suite.collect(tmp_path)
    assert ids is None and "exit" in why
    root = _repo(tmp_path / "x")
    run = tmp_path / "run"
    suite.run(root, run, gpus=["0"])
    (root / "tests" / "suite" / "test_one.py").write_text("import not_a_module_anywhere\n", encoding="utf-8")
    _git(root, "commit", "-qam", "a judge whose tests do not import")
    rows = {r["name"]: r for r in op.gate_option_off(_ctx(root, run))}
    assert rows["option.off.present"]["verdict"] == "fail"


def test_5_present_compares_test_ids(tmp_path):
    root = _repo(tmp_path)
    run = tmp_path / "run"
    suite.run(root, run, gpus=["0"])
    # the run has test_one.py's two tests, but under other names: same count per file, ids missing
    j = (run / "junit.xml").read_text(encoding="utf-8")
    (run / "junit.xml").write_text(j.replace('name="test_a"', 'name="test_x"'), encoding="utf-8")
    rows = {r["name"]: r for r in op.gate_option_off(_ctx(root, run))}
    assert rows["option.off.present"]["verdict"] == "fail"
    assert "tests/suite/test_one.py::test_a" in rows["option.off.present"]["value"]["missing_first"]


class _Fake:
    def __init__(self, workdir):
        self.workdir = Path(workdir)

    def _dir(self, job):
        return self.workdir / job["id"]

    def _write(self, job):
        pass


def test_7_failed_runs_and_unfinished_suites_stay_out_of_the_history(tmp_path):
    fake = _Fake(tmp_path)
    (tmp_path / "job-0001-gate").mkdir()
    Jobs._record(fake, {"id": "job-0001-gate", "tool": "gate", "argv": ["gate", "--level", "1"], "exit_code": 1},
                 15.0)
    assert plan.history(tmp_path) == []
    (tmp_path / "job-0002-operator_gate" / "suite").mkdir(parents=True)
    (tmp_path / "job-0002-operator_gate" / "suite" / "summary.json").write_text(
        json.dumps({"seconds": 9000.0, "gpus": ["0"], "timed_out": True, "shards": []}), encoding="utf-8")
    Jobs._record(fake, {"id": "job-0002-operator_gate", "tool": "operator_gate", "argv": ["operator", "gate", "x"],
                        "exit_code": 0}, 10000.0)
    assert plan.history(tmp_path) == []                    # neither the suite nor the gate with the suite's hours
    (tmp_path / "job-0002-operator_gate" / "suite" / "summary.json").write_text(
        json.dumps({"seconds": 9000.0, "gpus": ["0"], "shards": []}), encoding="utf-8")
    Jobs._record(fake, {"id": "job-0002-operator_gate", "tool": "operator_gate", "argv": ["operator", "gate", "x"],
                        "exit_code": 0}, 10000.0)
    rows = {h["stage"]: h["seconds"] for h in plan.history(tmp_path)}
    assert rows == {"full_suite": 9000.0, "operator_gate": 1000.0}


def test_8_a_broken_record_does_not_stop_the_page_writer(tmp_path):
    (tmp_path / "job-0001-x").mkdir()
    (tmp_path / "job-0001-x" / "job.json").write_text("[1, 2]", encoding="utf-8")     # not an object
    (tmp_path / status_page.PLAN_FILE).write_text('{"stages": [{"no_title": 1}]}', encoding="utf-8")
    status_page.write_job(tmp_path / "job-0001-x")
    status_page.write_index(tmp_path)                                # neither raises


def test_9_the_quick_note_only_when_the_case_says_quick(tmp_path):
    def case(run):
        p = tmp_path / ("quick" if run else "unset") / "case.toml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('[case]\nanchor = "sphere-re100-3d"\nlevel = 1\n\n[knobs]\nd = [16]\n' + run, encoding="utf-8")
        return p

    unset = plan.plan(1, spec_path=case(""))
    quick = plan.plan(1, spec_path=case("\n[run]\nquick = true\n"))
    assert not any("quick = true" in n for n in unset["notes"])
    assert any("quick = true" in n for n in quick["notes"])
