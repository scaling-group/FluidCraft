"""certify keeps the case's report (its results) beside the certificate, and the job's answer carries a summary.

Found in the agent trial: a full three-grid certificate of a sphere variant passed, but the drag coefficients it
had computed were nowhere to be read (the certificate holds checks and the report's hash, not the report). The next
run showed that the whole report of a full run is too large for an agent's tool answer, so the answer carries a
summary (every number, long histories shortened) and names the file."""

import json
from pathlib import Path

from fluidcraft.agent.tools import Toolbox

ROOT = Path(__file__).resolve().parents[2]


def test_certify_keeps_and_returns_the_report(tmp_path):
    tb = Toolbox(root=ROOT, workdir=tmp_path / "jobs", level=0)
    r = tb.certify(case="taylor-green-abc", quick=True, wait_seconds=600)
    assert r["status"] == "finished" and r["exit_code"] == 0
    summ = r["report_summary"]
    assert summ["case"] and "spatial_2d" in summ
    folder = tmp_path / "jobs" / r["job_id"]
    on_disk = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert on_disk["case"] == summ["case"] and r["report_file"].endswith("report.json")
    # the certificate's hash is the hash of a report; job_result carries the summary too
    assert r["result"]["run"]["report_sha256"]
    assert tb.job_result(r["job_id"])["report_summary"] == summ


def test_a_large_report_is_summarised():
    from fluidcraft.agent.jobs import REPORT_SUMMARY_CHARS, report_summary

    rows = [{"d": d, "c_d": 1.1 + d * 1e-3, "history": [0.5 * k for k in range(20000)]} for d in (16, 24, 32)]
    report = {"case": "X", "rows": rows, "field": [[1.0] * 300 for _ in range(300)]}
    assert len(json.dumps(report)) > 10 * REPORT_SUMMARY_CHARS
    s = report_summary(report)
    assert len(json.dumps(s)) <= REPORT_SUMMARY_CHARS
    assert [r["c_d"] for r in s["rows"]] == [r["c_d"] for r in rows]
    assert s["rows"][0]["history"].startswith("<20000 values")


def test_a_stored_report_writes_no_report(tmp_path):
    tb = Toolbox(root=ROOT, workdir=tmp_path / "jobs", level=0)
    first = tb.certify(case="taylor-green-abc", quick=True, wait_seconds=600)
    stored = tmp_path / "jobs" / first["job_id"] / "result.json"
    rel = stored.relative_to(tmp_path)
    tb2 = Toolbox(root=tmp_path, workdir=tmp_path / "jobs2", level=0)
    again = tb2.certify(case="taylor-green-abc", report=str(rel), wait_seconds=600)
    assert "--report-out" not in again["command"]
