"""The live status pages of the agent tools, the full suite sharded over GPUs (option.off launched from the operator
gate) and the history that lets ``fluidcraft plan`` learn the suite's time."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET

from fluidcraft.agent import status_page
from fluidcraft.harness.operators import gates as op
from fluidcraft.harness import plan
from fluidcraft.harness.operators import suite


def test_progress_lines_of_runs_and_of_the_suite():
    assert status_page.progress_of("B22 run 2 of 3 (d8): step 40/400; work 380/1000\n")["fraction"] == 0.38
    p = status_page.progress_of("gate: gate ref.order\ngate: gate option.off\nsuite: 2 shard(s), work 125/1000\n")
    assert p["gate"] == "option.off" and p["gates_started"] == 2 and p["fraction"] == 0.125
    assert status_page.progress_of("nothing to see") == {}


def _job(folder, tool="certify", started=None, expected=None, end=None, err=""):
    folder.mkdir(parents=True)
    job = {"id": folder.name, "tool": tool, "command": f"fluidcraft {tool}", "status": "running",
           "started": started or time.time() - 60}
    if expected:
        job["expected"] = expected
    (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (folder / "stderr.txt").write_text(err, encoding="utf-8")
    if end is not None:
        (folder / "exit.json").write_text(json.dumps(end), encoding="utf-8")


def test_job_and_index_pages_refresh_and_show_the_estimate(tmp_path):
    jobs = tmp_path                         # the job folders sit in the server's work directory
    exp = {"stage": "certify_quick", "estimate_s": 100.0, "range_s": [80.0, 130.0], "basis": "recorded"}
    _job(jobs / "job-0001-certify", expected=exp, err="B22 run 1 of 1 (d4): step 30/100; work 300/1000\n")
    page = status_page.write_job(jobs / "job-0001-certify").read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' in page and "job-0001-certify" in page
    st = status_page.job_state(jobs / "job-0001-certify")
    assert st["progress"]["fraction"] == 0.3 and st["eta_s"] is not None and st["eta_s"] > 0
    (tmp_path / status_page.PLAN_FILE).write_text(json.dumps(plan.plan(1, session=False)), encoding="utf-8")
    index = status_page.write_index(tmp_path).read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' in index and "job-0001-certify" in index
    # no machine path on the pages (they are shown to the user and photographed for the record)
    assert str(tmp_path) not in page and str(tmp_path) not in index


def test_a_job_past_its_range_is_flagged(tmp_path):
    exp = {"stage": "gate_l1", "estimate_s": 10.0, "range_s": [8.0, 12.0], "basis": "recorded"}
    _job(tmp_path / "job-0002-gate", tool="gate", started=time.time() - 60, expected=exp)
    assert status_page.job_state(tmp_path / "job-0002-gate")["over"] is True


def test_shards_balance_the_recorded_times():
    weights = {"tests/suite/test_a.py": 100.0, "tests/suite/test_b.py": 60.0, "tests/suite/test_c.py": 40.0, "tests/suite/test_d.py": 1.0}
    groups = suite.shards(sorted(weights) + ["tests/suite/test_new.py"], 2, weights)
    loads = [sum(weights.get(f, 40.0) for f in g) for g in groups]   # a new file weighs a typical file
    assert len(groups) == 2 and max(loads) - min(loads) <= 41.0
    assert sorted(f for g in groups for f in g) == sorted(list(weights) + ["tests/suite/test_new.py"])


def _tiny_repo(root):
    (root / "tests" / "suite").mkdir(parents=True)
    (root / "tests" / "suite" / "test_one.py").write_text("def test_a():\n    assert 1\n\ndef test_b():\n    assert 2\n",
                                                encoding="utf-8")
    (root / "tests" / "suite" / "test_two.py").write_text(
        "import pytest\n\ndef test_c():\n    assert 3\n\ndef test_d():\n    pytest.skip('not on this machine')\n",
        encoding="utf-8")
    (root / "tests" / "suite" / "test_three.py").write_text("def test_e():\n    assert 4\n", encoding="utf-8")


def test_the_suite_runs_in_shards_and_joins_its_outputs(tmp_path):
    root, out = tmp_path / "repo", tmp_path / "run"
    _tiny_repo(root)
    summ = suite.run(root, out, gpus=["0", "1"], code_tree="abc")
    assert summ["counts"] == {"passed": 4, "skipped": 1} and len(summ["shards"]) == 2
    assert summ["code_tree"] == "abc" and not summ["timed_out"]
    assert sorted(f for s in summ["shards"] for f in s["files"]) == suite.test_files(root)
    assert set(summ["files"]) == set(suite.test_files(root))
    text = (out / "pytest.txt").read_text(encoding="utf-8")
    assert text.rstrip().splitlines()[-1].startswith("===== 4 passed, 1 skipped in ")
    assert any(ln.replace(chr(92), "/").startswith("SKIPPED [1] tests/suite/test_two.py") for ln in text.splitlines())
    ids = suite.junit_ids(out)
    assert ids["tests/suite/test_one.py::test_a"] == "passed" and ids["tests/suite/test_two.py::test_d"] == "skipped"
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["shards"][0]["seconds"] > 0


def _fake_run(run, summary_line, skips=(), code="abc", junit=()):
    run.mkdir(parents=True)
    (run / "pytest.txt").write_text("\n".join(list(skips) + [f"===== {summary_line} ====="]) + "\n",
                                    encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"code_tree": code}), encoding="utf-8")
    root = ET.Element("testsuites")
    ts = ET.SubElement(root, "testsuite")
    for cls, name in junit:
        ET.SubElement(ts, "testcase", classname=cls, name=name)
    ET.ElementTree(root).write(run / "junit.xml", encoding="utf-8")


def test_option_off_reads_a_run_and_checks_its_code_failures_and_skips(tmp_path, monkeypatch):
    op.init(tmp_path, "demo-scheme", "convection", "quick")
    monkeypatch.setattr(op, "content_tree", lambda root, name: "abc")
    good = tmp_path / "good"
    skips = [f"SKIPPED [8] tests/suite/test_cuda_kernels.py:10: neither mover fits this 3D case"]
    _fake_run(good, "100 passed, 8 skipped in 5.00s", skips)
    rows = {r["name"]: r for r in op.gate_option_off(op.Context(tmp_path, "demo-scheme", 1, suite_run=good))}
    assert rows["option.off.failed"]["verdict"] == "pass"
    assert rows["option.off.skipped"]["verdict"] == "pass"
    assert rows["option.off.skip_reasons"]["verdict"] == "pass"
    assert "option.off.code" not in rows
    # a run of other code, a failure, a skip that names the option
    bad = tmp_path / "bad"
    opt = op.Context(tmp_path, "demo-scheme", 1).option
    _fake_run(bad, "99 passed, 1 failed, 8 skipped in 5.00s",
              [f"SKIPPED [8] tests/suite/test_x.py:3: {opt} is not built here"], code="other")
    rows = {r["name"]: r for r in op.gate_option_off(op.Context(tmp_path, "demo-scheme", 1, suite_run=bad))}
    assert rows["option.off.code"]["verdict"] == "fail"
    assert rows["option.off.failed"]["verdict"] == "fail"
    assert rows["option.off.skip_reasons"]["verdict"] == "fail"


def test_option_off_without_a_run_says_how_to_get_one(tmp_path):
    op.init(tmp_path, "demo-scheme", "convection", "quick")
    (r,) = op.gate_option_off(op.Context(tmp_path, "demo-scheme", 1))
    assert r["verdict"] == "n/a" and "run_suite" in r["note"]


def test_suite_history_is_recorded_apart_and_scales_by_gpus(tmp_path):
    summ = {"seconds": 6000.0, "gpus": ["0", "1"], "shards": [{"seconds": 5900.0, "files": ["a"]},
                                                              {"seconds": 6000.0, "files": ["b"]}]}
    row = plan.record_suite(tmp_path, summ, 0)
    assert row["stage"] == "full_suite" and row["gpus"] == 2 and len(row["shards"]) == 2
    assert plan.record_suite(tmp_path, dict(summ, timed_out=True), 1) is None
    hist = plan.history(tmp_path)
    one = plan.suite_estimate(hist, 1)
    two = plan.suite_estimate(hist, 2)
    assert abs(one["estimate_s"] - 6000.0 * 2 / 1.15) < 1.0 and abs(two["estimate_s"] - 6000.0) < 1.0
    assert "here" in two["basis"]


def test_the_suite_is_tied_to_the_code_on_disk(tmp_path):
    import subprocess

    for d in ("src", "tests/suite", "cases/x"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "suite" / "test_a.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    first = op.content_tree(tmp_path, "x")
    assert first is not None
    (tmp_path / "cases" / "x" / "report.txt").write_text("a report\n", encoding="utf-8")
    assert op.content_tree(tmp_path, "x") == first              # a file written into the change's folder: same code
    (tmp_path / "src" / "a.py").write_text("A = 2\n", encoding="utf-8")
    assert op.content_tree(tmp_path, "x") != first              # an uncommitted edit of the code: other code


def test_the_plan_page_shows_the_suite_inside_the_operator_gate(tmp_path):
    p3 = plan.plan(3, operator="demo", gpus=2)
    (tmp_path / status_page.PLAN_FILE).write_text(json.dumps(p3), encoding="utf-8")
    _job(tmp_path / "job-0001-operator_gate", tool="operator_gate")
    (tmp_path / "job-0001-operator_gate" / "suite").mkdir()
    (tmp_path / "job-0001-operator_gate" / "suite" / "shard-0.txt").write_text("..", encoding="utf-8")
    index = status_page.index_page(tmp_path)
    assert "job-0001-operator_gate (suite)" in index and 'http-equiv="refresh"' in index
    (tmp_path / "job-0001-operator_gate" / "suite" / "summary.json").write_text(
        json.dumps({"seconds": 5000.0, "counts": {"passed": 10}}), encoding="utf-8")
    rows = [s for s in [status_page.suite_state(tmp_path / "job-0001-operator_gate" / "suite",
                                           status_page.job_state(tmp_path / "job-0001-operator_gate"))]]
    assert rows[0]["state"] == "finished" and rows[0]["elapsed_s"] == 5000.0


def test_the_suite_share_gives_the_time_left_of_the_suite(tmp_path):
    exp = {"stage": "operator_gate", "estimate_s": 9000.0, "range_s": [7000.0, 12000.0], "basis": "recorded"}
    now = time.time()
    _job(tmp_path / "job-0003-operator_gate", tool="operator_gate", started=now - 3000, expected=exp,
         err="gate: gate option.off\nsuite: 2 shard(s), work 250/1000\n")
    (tmp_path / "job-0003-operator_gate" / "suite").mkdir()
    (tmp_path / "job-0003-operator_gate" / "suite" / "start.json").write_text(json.dumps({"t": now - 1000}))
    st = status_page.job_state(tmp_path / "job-0003-operator_gate", now)
    assert st["progress"]["of_what"] == "suite" and abs(st["eta_s"] - 3000.0) < 1.0
    assert "of the full suite's tests" in status_page.job_page(tmp_path / "job-0003-operator_gate", now)
    # a step counter of one simulation is shown but does not set the time left
    p = status_page.progress_of("step 10/100\n")
    assert p == {"step": 10, "of": 100}


def test_the_time_left_counts_down_between_progress_lines(tmp_path):
    import os

    exp = {"stage": "certify_quick", "estimate_s": 100.0, "range_s": [80.0, 130.0], "basis": "recorded"}
    now = time.time()
    _job(tmp_path / "job-0004-certify", started=now - 90, expected=exp,
         err="B22 run 1 of 1 (d4): t=1.00 steps=50; work 500/1000\n")
    os.utime(tmp_path / "job-0004-certify" / "stderr.txt", (now - 40, now - 40))   # the line came at 50 s
    st = status_page.job_state(tmp_path / "job-0004-certify", now)
    assert abs(st["eta_s"] - 10.0) < 1.0           # 50 s left at the line, 40 s of them gone
