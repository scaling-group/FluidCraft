"""The run page (``fluidcraft runs serve``, ``fluidcraft session``): its JSON, its page, its stop path
and where it listens. A fixture job folder holds an L2 compose-gate report, an L1 certificate and a running gate."""

from __future__ import annotations

import http.client
import json
import time
from pathlib import Path

import pytest

from fluidcraft.agent import run_page, status_page


def _job(root: Path, jid: str, tool: str, stage: str, *, started, ended=None, exit_code=0, stdout=None,
         stderr="", expected_s=100.0):
    d = root / jid
    d.mkdir(parents=True)
    job = {"id": jid, "tool": tool, "command": f"fluidcraft {tool}", "status": "finished" if ended else "running",
           "started": started, "expected": {"stage": stage, "estimate_s": expected_s,
                                            "range_s": [0.8 * expected_s, 1.3 * expected_s], "basis": "recorded"}}
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (d / "stderr.txt").write_text(stderr, encoding="utf-8")
    if ended:
        (d / "exit.json").write_text(json.dumps({"exit_code": exit_code, "ended": ended}), encoding="utf-8")
        (d / "stdout.txt").write_text(json.dumps(stdout), encoding="utf-8")
    return d


L2_REPORT = {"composition": {"name": "cylinder-heat-buoyancy"}, "verdict": "pass", "checks": [
    {"name": "compose.manifest", "value": {"modules": 1}, "threshold": "the recipe table", "verdict": "pass"},
    {"name": "compose.lockstep", "value": 3.1e-13, "threshold": 1e-10, "verdict": "pass"},
    {"name": "compose.invariants", "value": {"heat_balance": 2e-12}, "threshold": {"heat_balance": 1e-9},
     "verdict": "pass"},
    {"name": "regress.affected", "value": None, "threshold": "every affected test passes", "verdict": "n/a",
     "note": "not run (--regress)"}]}
L1_CERT = {"certificate": "fluidcraft-certificate/2", "level": 1, "verdict": "fail",
           "says": "the run failed at least one check (see checks)",
           "does_not_say": "a quick run is a health check on a coarse, short grid: it says nothing about accuracy",
           "checks": [{"name": "finite", "value": True, "threshold": True, "verdict": "pass"},
                      {"name": "c_d", "value": 1.2345, "threshold": [1.0, 1.5], "verdict": "fail",
                       "note": "outside the range"}]}


@pytest.fixture
def workdir(tmp_path):
    w = tmp_path / "jobs"
    now = time.time()
    plan = {"schema": "fluidcraft-plan/1", "level": 2, "compose": str(tmp_path / "cases" / "x" / "compose.toml"),
            "stages": [{"stage": "compose_check", "title": "compose check", "estimate_s": 20, "range_s": [15, 30]},
                       {"stage": "compose_gate_regress", "title": "compose gate", "estimate_s": 100,
                        "range_s": [80, 130]},
                       {"stage": "gate_l2", "title": "gate --scope compose", "estimate_s": 200, "range_s": [150, 260]},
                       {"stage": "session", "title": "the agent's own work", "estimate_s": 300,
                        "range_s": [120, 600]}],
            "total": {"estimate_s": 620, "range_s": [365, 1020]}}
    w.mkdir()
    (w / status_page.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    _job(w, "job-0001-compose_gate", "compose_gate", "compose_gate_regress", started=now - 300, ended=now - 200,
         stdout=L2_REPORT)
    d = _job(w, "job-0002-certify", "certify", "certify_quick", started=now - 190, ended=now - 100,
             exit_code=1, stdout=L1_CERT)
    (d / "figs").mkdir()
    (d / "figs" / "flow.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    _job(w, "job-0003-gate", "gate", "gate_l2", started=now - 50,
         stderr="gate: gate compose.lockstep\nstep 3/20\n")
    return w


def test_the_state_json(workdir, tmp_path):
    s = run_page.state(workdir, tmp_path)
    assert s["schema"] == run_page.STATE_SCHEMA
    assert set(s) >= {"header", "overall", "steps", "other_jobs", "checks", "pictures"}
    assert s["header"]["level"] == 2 and s["header"]["name"] == "cases/x/compose.toml"
    assert {"tier", "device"} <= set(s["header"]["tier"])
    by = {x["stage"]: x for x in s["steps"]}
    assert [x["stage"] for x in s["steps"]] == ["compose_check", "compose_gate_regress", "gate_l2"]
    assert by["compose_check"]["state"] == "waiting" and by["compose_gate_regress"]["state"] == "done"
    assert by["gate_l2"]["state"] == "running" and "step 3/20" in by["gate_l2"]["log"]
    assert s["other_jobs"][0]["id"] == "job-0002-certify" and s["other_jobs"][0]["state"] == "failed"
    o = s["overall"]
    assert o["running"] and o["estimate_s"] == 620 and 299 <= o["elapsed_s"] <= 310 and not o["over"]
    assert s["pictures"] == [{"job": "job-0002-certify", "file": "figs/flow.png", "kind": "image"}]


def test_checks_read_as_plain_sentences(workdir, tmp_path):
    s = run_page.state(workdir, tmp_path)
    assert "validation" in s["does_not_show"]                       # once per page
    l2 = next(c for c in s["checks"] if c["job"] == "job-0001-compose_gate")
    l1 = next(c for c in s["checks"] if c["job"] == "job-0002-certify")
    assert l2["verdict"] == "pass" and "composition" in l2["shows"] and l2["does_not_show"] is None
    texts = [r["sentence"] for r in l2["rows"]]
    assert "GPU and reference layer agree step by step: largest difference 3.1e-13, limit 1e-10." in texts
    assert l1["verdict"] == "fail" and l1["verdict_line"] == "Fail: 1 check failed (c_d)."
    assert "a quick run" in l1["does_not_show"]                     # the certificate's own note stays
    assert "c_d: 1.2, within 1 to 1.5. Outside the range." in [r["sentence"] for r in l1["rows"]]
    for c in s["checks"]:                                           # never a JSON blob
        assert not any("{" in r["sentence"] or "[" in r["sentence"] for r in c["rows"]), c


def _r(name, value=None, threshold=None, verdict="pass", note=None):
    return {"name": name, "value": value, "threshold": threshold, "verdict": verdict, "note": note}


def test_compose_templates():
    assert run_page.plain(_r("compose.manifest", {"problems": [], "modules": {"a": ["x"]}})) == \
        "Manifest: modules known, every required point present."
    assert run_page.plain(_r("compose.manifest", {"problems": ["unknown class x"]}, verdict="fail")) == \
        "Manifest problems: unknown class x."
    assert run_page.plain(_r("compose.recipe", {"problems": []})).startswith("Device recipe: every module runs")
    lock = _r("compose.lockstep", {"u": 1.41e-15, "phi": 1.64e-14, "T": 1.66e-15, "iterations_equal": True,
                                   "steps": 20, "seed": 7},
              {"velocity": 1e-10, "temperature": 1e-10, "potential": 1e-8, "iterations": "equal"})
    assert run_page.plain(lock) == ("GPU and reference layer agree step by step over 20 steps: largest difference "
                                   "1.7e-15 (temperature), limit 1e-10 (the field closest to its own limit). "
                                   "Solver iterations equal.")
    assert run_page.plain(_r("compose.repeat", {"hash": "ab", "again": "ab"}, "bit for bit")) == \
        "Same result twice, bit for bit."
    assert run_page.plain(_r("compose.invariants", {"divergence": 9.01e-12, "heat_balance": 5.17e-11},
                            {"divergence": 1e-6, "heat_balance": 1e-6})) == \
        "Conservation holds: divergence 9.0e-12, heat balance 5.2e-11 (limit 1e-6)."
    assert run_page.plain(_r("compose.isolation", {"changed": ["cases/x/compose.toml"], "offending": []})) == \
        "Only new files added (1); no protected file changed."
    na = _r("regress.affected", {"plan": {"tests": ["a", "b"], "catalogue": ["c"]}}, verdict="n/a",
            note="not run (--regress)")
    assert run_page.plain(na) == "The regression stage (2 affected test files and 1 catalogue cases) was not run in " \
                                "this session."
    line = run_page.verdict_line({"verdict": "incomplete"}, [na])
    assert line == ("Incomplete: the regression stage (affected tests and catalogue cases) was not run in this "
                    "session. Everything that ran passed.")


def test_gate_and_certificate_templates():
    assert run_page.plain(_r("judge.paths")) == "Only files the level allows were changed."
    assert run_page.plain(_r("scan.python")) == "Code scan (python): nothing forbidden found."
    assert run_page.plain(_r("spec.schema")) == "The case file follows the schema."
    assert run_page.plain(_r("finite", True, True)) == "Every number stayed finite."
    assert run_page.plain(_r("ran", True, True)) == "The run started and finished."
    assert run_page.plain(_r("errors", 0, 0)) == "No errors reported."
    assert run_page.verdict_line({"verdict": "pass"}, []) == "Pass: every check passed."
    assert run_page.verdict_line({"verdict": "pass (reference layer)"}, []).startswith("Pass on the reference layer")


def test_operator_templates():
    assert run_page.plain(_r("criteria.frozen.hash")) == "The criteria are unchanged since they were frozen."
    assert run_page.plain(_r("ref.order.operator2d", 2.0003, [1.85, 2.15])) == \
        "Order of accuracy 2.0 (window 1.85 to 2.15)."
    assert run_page.plain(_r("cuda.lockstep.rhs.channel", 3.2e-13, 1e-12)) == \
        "GPU and reference layer agree step by step: largest difference 3.2e-13, limit 1e-12."
    assert run_page.plain(_r("cuda.determinism.ref_repeat", True, "bitwise")) == "Same result twice, bit for bit."
    assert run_page.plain(_r("option.off.failed", {"failed": 0, "summary": "1486 passed, 8 skipped in 2.0s"}, 0)) == \
        "Full test suite with the option off: no failure (1486 passed, 8 skipped)."
    assert run_page.plain(_r("option.off.present", {"judge_tests": 1484, "missing": 0})) == \
        "Every test of the judge is in the run (1484)."
    assert run_page.plain(_r("option.off.skipped", {"count": 8}, 8)) == "Skipped tests: 8 (baseline 8)."
    assert run_page.plain(_r("option.off.skip_reasons", {"skips_naming_the_change": []})) == \
        "No skipped test is caused by the change."


def test_the_fallback_never_prints_a_json_blob():
    assert run_page.plain(_r("mystery.ratio", 1.23456, 2.0)) == "mystery.ratio: 1.2, limit 2."
    assert run_page.plain(_r("mystery.pair", {"left": 0.123456, "right_side": 98765.4}, [0, 1e5])) == \
        "mystery.pair: left 0.12, right side 9.9e4, within 0 to 100000."
    assert run_page.plain(_r("mystery.blob", {"a": [1, 2, {"b": 3}]}, {"c": "d"})) == "mystery.blob."
    assert run_page.plain(_r("mystery.na", None, None, "n/a", "no GPU here")) == \
        "Not checked here: mystery.na (no GPU here)."
    assert [run_page.num(x) for x in (1234.5, 99.5, 0.25, 9.01e-12)] == ["1200", "100", "0.25", "9.0e-12"]


def test_over_the_estimate_is_said_plainly_and_is_no_failure(workdir, tmp_path):
    plan = json.loads((workdir / status_page.PLAN_FILE).read_text(encoding="utf-8"))
    plan["total"] = {"estimate_s": 100, "range_s": [80, 130]}
    (workdir / status_page.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    o = run_page.state(workdir, tmp_path)["overall"]
    assert o["over"] and "over the estimate" in o["note"] and "fail" not in o["note"]


@pytest.fixture
def server(workdir, tmp_path):
    stopped = []
    httpd, url = run_page.serve(workdir, tmp_path, 0, token="T0K", cancel=lambda j: stopped.append(j) or {"ok": j})
    yield httpd, stopped
    httpd.shutdown()


def _req(httpd, method, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    return r.status, r.read()


def test_the_server_listens_on_loopback_only_and_wants_its_token(server):
    httpd, _ = server
    assert httpd.server_address[0] == "127.0.0.1" and httpd.run_page_url.startswith("http://127.0.0.1:")
    assert _req(httpd, "GET", "/api/state")[0] == 403
    code, body = _req(httpd, "GET", "/api/state?token=T0K")
    assert code == 200 and json.loads(body)["schema"] == run_page.STATE_SCHEMA
    code, page = _req(httpd, "GET", "/?token=T0K")
    assert code == 200 and b'id="steps"' in page and b"setInterval(tick, 3000)" in page
    code, raw = _req(httpd, "GET", "/api/raw?job=job-0001-compose_gate&token=T0K")
    assert code == 200 and json.loads(raw)["verdict"] == "pass"
    assert _req(httpd, "GET", "/files/job-0002-certify/figs/flow.png?token=T0K")[0] == 200
    assert _req(httpd, "GET", "/files/job-0002-certify/../job-0001-compose_gate/stdout.txt?token=T0K")[0] == 404


def test_the_stop_path_needs_the_token_and_the_pages_origin(server):
    httpd, stopped = server
    port = httpd.server_address[1]
    host = f"127.0.0.1:{port}"
    good = {"Origin": f"http://{host}", "Host": host}
    assert _req(httpd, "POST", "/api/stop?job=job-0003-gate", dict(good))[0] == 403            # no token
    assert _req(httpd, "POST", "/api/stop?job=job-0003-gate", dict(good, **{"X-FluidCraft-Token": "x"}))[0] == 403
    evil = {"Origin": "http://evil.example", "Host": host, "X-FluidCraft-Token": "T0K"}
    assert _req(httpd, "POST", "/api/stop?job=job-0003-gate", evil)[0] == 403
    assert _req(httpd, "POST", "/api/stop?job=job-0003-gate", {"Host": host, "X-FluidCraft-Token": "T0K"})[0] == 403
    assert stopped == []
    code, body = _req(httpd, "POST", "/api/stop?job=job-0003-gate", dict(good, **{"X-FluidCraft-Token": "T0K"}))
    assert code == 200 and stopped == ["job-0003-gate"]
    # through an SSH tunnel the page is localhost:PORT; the Origin then matches the Host it was sent to
    assert run_page.origin_ok("http://localhost:9999", "localhost:9999")
    assert not run_page.origin_ok("http://localhost:9999", "localhost:8888")
    assert not run_page.origin_ok("http://10.0.0.5:9999", "10.0.0.5:9999")


def test_a_lighter_run_stands_for_its_plan_step(tmp_path):
    w = tmp_path / "jobs"
    w.mkdir()
    now = time.time()
    plan = {"level": 2, "stages": [{"stage": "compose_gate_regress", "title": "compose gate with --regress",
                                    "estimate_s": 2500, "range_s": [2000, 3000]},
                                   {"stage": "gate_l2", "title": "gate --scope compose", "estimate_s": 2600,
                                    "range_s": [2100, 3500]}],
            "total": {"estimate_s": 5100, "range_s": [4100, 6500]}}
    (w / status_page.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    _job(w, "job-0001-compose_gate", "compose_gate", "compose_gate", started=now - 90, ended=now - 20,
         stdout=L2_REPORT)
    s = run_page.state(w, tmp_path)
    step = s["steps"][0]
    assert step["state"] == "done" and step["job"] == "job-0001-compose_gate"
    assert step["note"] == "without the regression stage" and s["other_jobs"] == []
    assert s["overall"]["not_started"] == ["gate --scope compose"] and not s["overall"]["running"]


def _browser():
    """A headless Chromium-family browser: FLUIDCRAFT_TEST_BROWSER, one on the PATH, or Edge/Chrome in the
    Windows program folders."""
    import os
    import shutil

    cands = [os.environ.get("FLUIDCRAFT_TEST_BROWSER")]
    cands += [shutil.which(n) for n in ("chromium", "chromium-browser", "google-chrome", "msedge", "chrome")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            cands += [str(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                      str(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")]
    return next((c for c in cands if c and Path(c).exists()), None)


def test_review_hostile_file_names_and_log_lines_do_not_inject_script(tmp_path):
    import subprocess

    w = tmp_path / "jobs"
    w.mkdir()
    hostile = "a'onerror='window.HIT=1'x.png"
    d = _job(w, "job-0001-certify", "certify", "certify_quick", started=time.time() - 5,
             stderr="<script>window.HIT=2</script>\n<img src=x onerror=window.HIT=3>\n")
    (d / hostile).write_bytes(b"\x89PNG\r\n\x1a\n")
    s = run_page.state(w, tmp_path)
    assert s["pictures"][0]["file"] == hostile and "<script>" in s["steps"][0]["log"] if s["steps"] else True
    # static: no inline handlers in the page, the escape covers quotes, URLs are encoded
    assert "onclick" not in run_page.PAGE and "&#39;" in run_page.PAGE and "encodeURIComponent" in run_page.PAGE
    browser = _browser()
    if browser is None:
        pytest.skip("no headless browser here (the static checks above ran)")
    httpd, url = run_page.serve(w, tmp_path, 0)
    try:
        dom = subprocess.run([browser, "--headless=new", "--disable-gpu", "--virtual-time-budget=4000",
                              "--dump-dom", url], capture_output=True, text=True, timeout=120).stdout
    finally:
        httpd.shutdown()
    assert "job-0001-certify" in dom                                 # the page did render the state
    from html.parser import HTMLParser

    found = {"scripts": 0, "handlers": []}

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            found["scripts"] += tag == "script"
            found["handlers"] += [(tag, k) for k, _ in attrs if k.lower().startswith("on")]

    P().feed(dom)
    assert found["scripts"] == 1 and found["handlers"] == []         # only the page's own script, no handler


def test_review_stop_refuses_a_finished_job_and_files_are_unquoted(workdir, tmp_path):
    httpd, url = run_page.serve(workdir, tmp_path, 0, token="T0K")
    try:
        port = httpd.server_address[1]
        host = f"127.0.0.1:{port}"
        h = {"Origin": f"http://{host}", "Host": host, "X-FluidCraft-Token": "T0K"}
        assert _req(httpd, "POST", "/api/stop?job=job-0001-compose_gate", h)[0] == 409      # ended
        with pytest.raises(run_page.FinishedJob):
            run_page.cancel_folder(workdir / "job-0001-compose_gate")
        d = workdir / "job-0002-certify" / "figs"
        (d / "flow field #2.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        assert _req(httpd, "GET", "/files/job-0002-certify/figs/flow%20field%20%232.png?token=T0K")[0] == 200
        assert _req(httpd, "GET", "/files/job-0002-certify/%2e%2e/job-0001-compose_gate/stdout.txt?token=T0K")[0] \
            == 404
        assert _req(httpd, "GET", "/api/state?token=%C3%A9")[0] == 403          # a non-ASCII token is refused
    finally:
        httpd.shutdown()


def test_review_stage_from_the_command_time_ends_pictures_once(tmp_path):
    w = tmp_path / "jobs"
    w.mkdir()
    now = time.time()
    plan = {"level": 1, "stages": [{"stage": "certify_full", "title": "full certificate", "estimate_s": 60,
                                    "range_s": [50, 80]}], "total": {"estimate_s": 60, "range_s": [50, 80]}}
    (w / status_page.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    d = _job(w, "job-0001-certify", "certify", "x", started=now - 100, ended=now - 40,
             stdout={"certificate": "fluidcraft-certificate/2", "mode": "full", "verdict": "pass", "checks": []})
    rec = json.loads((d / "job.json").read_text(encoding="utf-8"))
    rec.pop("expected")                                          # no estimate on record: no stage in it
    rec["argv"] = ["certify", "sphere-re100-3d"]
    (d / "job.json").write_text(json.dumps(rec), encoding="utf-8")
    # a job cancelled while queued: never started, no exit.json; the time must not keep growing
    q = w / "job-0002-gate"
    q.mkdir()
    (q / "job.json").write_text(json.dumps({"id": "job-0002-gate", "tool": "gate", "status": "cancelled",
                                            "started": None, "ended": now - 30}), encoding="utf-8")
    # the suite pseudo-job of an operator gate shares its folder: its pictures once
    g = _job(w, "job-0010-operator_gate", "operator_gate", "operator_gate", started=now - 90, ended=now - 50)
    (g / "suite").mkdir()
    (g / "suite" / "summary.json").write_text(json.dumps({"seconds": 30.0, "counts": {"passed": 3}}),
                                              encoding="utf-8")
    (g / "p.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    s = run_page.state(w, tmp_path, now)
    assert s["steps"][0]["state"] == "done" and s["steps"][0]["job"] == "job-0001-certify"
    assert not s["overall"]["running"] and 55 <= s["overall"]["elapsed_s"] <= 65
    assert [p["file"] for p in s["pictures"]] == ["p.png"]
    assert [d.name for d in sorted(w.glob("job-*"), key=run_page._job_number)][-1] == "job-0010-operator_gate"
