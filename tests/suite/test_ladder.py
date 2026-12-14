"""The staged ladder (``fluidcraft refine``, the run page's stages, Edit form, buttons and notes, ``session_events``):
numbers from fixture histories, the choices with their estimates, the edit of a case's own file and its re-preview,
the page's actions through the job runner's tools, and the security of every action path."""

from __future__ import annotations

import http.client
import json
import time
from pathlib import Path

import numpy as np
import pytest

from fluidcraft.agent import run_page, session
from fluidcraft.harness import ladder, preview

CASE = """# a cylinder for the page
[case]
anchor = "cylinder-re100-2d"
level = 1

[knobs]
lu = 10.0   # upstream
ld = 25.5
height = 20.0
"""


def _shedding(t0=0.0, t1=60.0, n=6000, st=0.165, cd=1.33, amp=0.33):
    t = np.linspace(t0, t1, n)
    cl = amp * np.sin(2 * np.pi * st * t) * (1 - np.exp(-(t - t0 + 1e-9) / 8))
    return t, cd + 0.01 * np.sin(4 * np.pi * st * t), cl


# ------------------------------------------------------------------------------------------------- numbers

def test_stats_are_data_from_the_periods_of_the_lift():
    t, cd, cl = _shedding()
    s = ladder.stats(t, cd, cl)
    assert s["cycles"] >= 6 and s["periods_used"] == 3
    assert abs(s["st"] - 0.165) < 1e-3 and abs(s["cd_mean"] - 1.33) < 1e-3 and abs(s["cl_amp"] - 0.33) < 5e-3
    assert abs(s["fft_period"] - 1 / 0.165) < 0.1
    assert len(s["change"]) == 3 and all(set(c) == {"t1", "period", "cd_mean", "cl_amp"} for c in s["change"])
    quiet = ladder.stats(t, cd, 1e-7 * np.sin(t))
    assert quiet["cycles"] == 0 and "no period" in quiet["note"]
    text = json.dumps(s) + json.dumps(quiet)
    for word in ("converged", "settled", "good enough", "pass"):
        assert word not in text


def test_compare_is_the_difference_to_the_stage_before():
    rows = {r["key"]: r for r in ladder.compare({"st": 0.160, "cd_mean": 1.40}, {"st": 0.164, "cd_mean": 1.35})}
    assert set(rows) == {"st", "cd_mean"}
    assert rows["st"]["diff"] == pytest.approx(0.004) and rows["cd_mean"]["rel"] == pytest.approx(-0.05 / 1.35)


def test_choices_carry_cells_memory_and_time_and_none_is_chosen():
    spec = {"lu": 10.0, "ld": 25.5, "height": 20.0}
    first = ladder.options("cylinder_re100_2d.run", spec, None, [])
    assert [o["kind"] for o in first] == ["look"] and first[0]["cells"] == 284 * 160 and first[0]["estimate_s"] is None
    look = {"stage": "first_look", "d": 8, "cells": 45440, "ns_per_cell_step": 200.0, "compile_s": 5.0,
            "peak_bytes": 2e8, "stats": {"period": 6.06}}
    opts = ladder.options("cylinder_re100_2d.run", spec, look, [look])
    kinds = [o["kind"] for o in opts]
    assert kinds == ["extend", "refine", "refine", "refine", "certify", "long", "stop"]
    r16 = opts[1]
    assert r16["d"] == 16 and r16["cells"] == 568 * 320 and r16["duration"] == 18.5 and r16["memory_gb"] > 0
    assert r16["estimate_s"] == pytest.approx(200e-9 * r16["cells"] * r16["steps"] + 5.0, rel=1e-3)
    assert opts[4]["available"] is False                    # B18 has no certified ladder in the harness
    rows = ladder.plan_choices("cylinder_re100_2d.run", spec, [look])
    assert [r["stage"] for r in rows] == ["S2", "S2", "S2", "S3", "S4"] and all(r["choice"] for r in rows)


def test_output_intervals_are_offered_with_their_effect():
    vals, errors = ladder.output_check({"history_dt": "0.1", "frame_dt": "", "state_every": "-1"})
    assert vals == {"history_dt": 0.1, "frame_dt": None} and "state_every" in errors
    a = ladder.output_advice({"period": 6.0}, {"history_dt": 0.05, "frame_dt": 0.5}, 18.0, 40000)
    assert a["samples_per_period"] == 120.0 and a["frames_per_period"] == 12.0
    assert a["suggestion"]["history_dt"] == [0.12, 0.3] and "suggestion" in a["suggestion"]["what"]
    assert [r["history_dt"] for r in a["history_size"]] == [0.05, 0.12, 0.3] and a["frames"]["count"] == 36
    assert ladder.output_flags({"history_dt": 0.1, "frame_dt": None, "state_every": 5}) == [
        "--history-dt", "0.1", "--state-every", "5.0"]


def test_b18_knobs_check_whole_cells_and_its_certificate_refuses_other_boxes():
    from fluidcraft.cases.bodies import cylinder_re100_2d
    from fluidcraft.harness import knobs

    vals = knobs.values(cylinder_re100_2d.KNOBS["run"], {"ld": 30.0}, False)
    assert cylinder_re100_2d.check(vals) == []
    bad = knobs.values(cylinder_re100_2d.KNOBS["run"], {"lu": 10.03}, False)
    assert cylinder_re100_2d.check(bad) and "whole number of cells" in cylinder_re100_2d.check(bad)[0]
    with pytest.raises(ValueError, match="outside"):
        knobs.values(cylinder_re100_2d.KNOBS["run"], {"re": 2000.0}, False)
    assert cylinder_re100_2d.look_runs(knobs.values(cylinder_re100_2d.KNOBS["run"], None, False))[0]["steps"] == 1920
    with pytest.raises(ValueError, match="smoke run"):
        cylinder_re100_2d.run(True, spec={"lu": 12.0})


# ------------------------------------------------------------------------------------------------- the case file

def _root(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "cases" / "cyl").mkdir(parents=True)
    (root / "cases" / "cyl" / "case.toml").write_text(CASE, encoding="utf-8")
    return root


def test_edit_writes_only_declared_valid_knobs_and_undo_puts_the_file_back(tmp_path):
    root, work = _root(tmp_path), tmp_path / "jobs"
    target = "cases/cyl/case.toml"
    f = session.form(root, target)
    assert f["file"] == target and {"lu", "ld", "height", "re", "look_d", "look_t", "d"} <= {x["name"] for x in
                                                                                             f["fields"]}
    before = (root / target).read_text(encoding="utf-8")
    for raw, key in (({"lu": "-3"}, "lu"), ({"lu": "abc"}, "lu"), ({"shell": "rm -rf"}, "shell"),
                     ({"lu": "10.03"}, "")):
        out = session.edit(root, work, target, raw)
        assert not out["ok"] and key in out["errors"]
        assert (root / target).read_text(encoding="utf-8") == before          # never written
    out = session.edit(root, work, target, {"ld": "30", "lu": "10"})
    assert out["ok"] and out["diff"] == [{"knob": "ld", "before": 25.5, "after": 30.0}]
    text = (root / target).read_text(encoding="utf-8")
    assert "ld = 30.0" in text and "lu = 10.0   # upstream" in text and text.startswith("# a cylinder")
    assert session.last_edit(work)["diff"][0]["after"] == 30.0
    back = session.undo(root, work, target)
    assert back["ok"] and (root / target).read_text(encoding="utf-8") == before
    assert not session.undo(root, work, target)["ok"]
    # only the case's own file: another path is refused
    (root / "other.toml").write_text(CASE, encoding="utf-8")
    assert not session.edit(root, work, "other.toml", {"ld": "30"})["ok"]
    assert session.case_path(root, "../repo/cases/cyl/case.toml") is not None
    assert session.case_path(root, str(tmp_path / "elsewhere" / "case.toml")) is None


def test_set_knobs_keeps_every_other_line():
    text = "[case]\nanchor = \"x\"\n\n[knobs]\na = 1 # keep\n\n[geometry]\nprogram = \"p\"\n"
    new = session.set_knobs(text, {"a": 2, "b": [16, 24]})
    assert new == "[case]\nanchor = \"x\"\n\n[knobs]\na = 2\nb = [16, 24]\n\n[geometry]\nprogram = \"p\"\n"


# ------------------------------------------------------------------------------------------------- the page

class FakeJobs:
    def __init__(self, workdir):
        self.workdir = workdir


class FakeToolbox:
    """The tools the page calls, recorded; previews are real (CPU, about a second)."""

    def __init__(self, root, workdir):
        self.root, self.jobs, self.calls = root, FakeJobs(workdir), []

    def _preview(self, target):
        n = 1 + len(list((self.jobs.workdir / "previews").glob("[0-9][0-9][0-9][0-9]")))
        folder = self.jobs.workdir / "previews" / f"{n:04d}"
        preview.preview(target, folder, self.root)
        (self.jobs.workdir / "previews" / "latest.json").write_text(json.dumps(
            {"n": n, "folder": f"previews/{n:04d}", "target": target, "time": time.time()}), encoding="utf-8")
        self.calls.append(("preview", target))
        return {"preview": n}

    def _look(self, target, wait):
        self.calls.append(("look", target))
        return {"job_id": "job-0010-look"}

    def _refine(self, target, d, duration, from_job, stage, wait):
        self.calls.append(("refine", target, d, duration, stage))
        return {"job_id": "job-0011-refine"}

    def _certify_case(self, target):
        self.calls.append(("certify", target))
        return {"job_id": "job-0012-certify"}


def _stage_job(w: Path, jid: str, tool: str, args: dict, report: dict | None, series: list, running=False):
    d = w / jid
    (d / "frames").mkdir(parents=True)
    now = time.time()
    rec = {"id": jid, "tool": tool, "command": f"fluidcraft {tool}", "status": "running" if running else "finished",
           "started": now - 60, "args": args}
    (d / "job.json").write_text(json.dumps(rec), encoding="utf-8")
    (d / "stderr.txt").write_text("", encoding="utf-8")
    (d / "frames" / "history.json").write_text(json.dumps({"series": series}), encoding="utf-8")
    if not running:
        (d / "exit.json").write_text(json.dumps({"exit_code": 0, "ended": now}), encoding="utf-8")
        (d / "stdout.txt").write_text(json.dumps(report), encoding="utf-8")
        (d / "result.json").write_text(json.dumps(report), encoding="utf-8")
    return d


def _series(label, t0, t1, cd):
    t, d, l = _shedding(t0, t1, 1200, cd=cd)
    return {"group": label, "label": label, "dt_out": 0.05, "t": t.tolist(), "C_D": d.tolist(), "C_L": l.tolist()}


@pytest.fixture
def page(tmp_path):
    root, w = _root(tmp_path), tmp_path / "jobs"
    w.mkdir()
    tb = FakeToolbox(root, w)
    tb._preview("cases/cyl/case.toml")
    s1 = _series("first_look_d8", 0.0, 60.0, 1.40)
    t, cd, cl = (np.asarray(s1[k]) for k in ("t", "C_D", "C_L"))
    look = {"stage": "first_look", "d": 8, "cells": 45440, "ns_per_cell_step": 150.0, "compile_s": 4.0,
            "seconds": 12.0, "stats": ladder.stats(t, cd, cl), "output": {"history_dt": 0.05, "dt_out": 0.05}}
    _stage_job(w, "job-0001-look", "look", {"target": "cases/cyl/case.toml"}, look, [s1])
    (w / "job-0001-look" / "state.npz").write_bytes(b"x")
    s2 = _series("refine_d16", 60.0, 78.5, 1.35)
    t, cd, cl = (np.asarray(s2[k]) for k in ("t", "C_D", "C_L"))
    ref = dict(look, stage="refine", d=16, cells=181760, stats=ladder.stats(t, cd, cl))
    _stage_job(w, "job-0002-refine", "refine", {"target": "cases/cyl/case.toml", "d": 16, "duration": 18.5}, ref,
               [s2])
    httpd, url = run_page.serve(w, root, 0, token="T0K", actions=session.PageActions(tb))
    yield httpd, tb, root, w
    httpd.shutdown()


def _post(httpd, path, body, token="T0K", origin=None, ctype="application/json"):
    host = f"127.0.0.1:{httpd.server_address[1]}"
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    h = {"Host": host, "Origin": origin or f"http://{host}", "Content-Type": ctype, "Content-Length": str(len(data))}
    if token:
        h["X-FluidCraft-Token"] = token
    c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=60)
    c.request("POST", path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw


def test_the_state_has_the_stages_their_numbers_and_the_difference(page):
    httpd, tb, root, w = page
    lad = run_page.state(w, root)["ladder"]
    assert [r["id"] for r in lad["runs"]] == ["S1", "S2"]
    s2 = lad["runs"][1]
    assert s2["compare_to"] == "job-0001-look"
    cd = next(c for c in s2["compare"] if c["key"] == "cd_mean")
    assert cd["diff"] == pytest.approx(-0.05, abs=2e-3)
    assert s2["output"]["dt_out"] == 0.05 and len(s2["series"][0]["t"]) <= run_page.PLOT_POINTS
    assert lad["advice"]["period"] == pytest.approx(1 / 0.165, rel=0.02) and lad["advice"]["suggestion"]
    kinds = [o["kind"] for o in lad["options"]]
    assert kinds[:3] == ["extend", "refine", "refine"] and lad["options"][1]["d"] == 24      # finer than D/h 16
    assert lad["form"]["file"] == "cases/cyl/case.toml"


def test_page_edit_rewrites_the_case_and_previews_again(page):
    httpd, tb, root, w = page
    code, out = _post(httpd, "/api/action", {"action": "edit", "knobs": {"ld": "30"}})
    assert code == 200 and out["diff"][0]["after"] == 30.0 and out["preview"] == 2
    assert ("preview", "cases/cyl/case.toml") in tb.calls
    setup = json.loads((w / "previews" / "0002" / "setup.json").read_text(encoding="utf-8"))
    assert setup["box"]["size"][0] == pytest.approx(40.0)                     # 10 upstream + 30 downstream
    code, out = _post(httpd, "/api/action", {"action": "edit", "knobs": {"ld": "-5"}})
    assert code == 400 and "ld" in out["errors"]
    code, out = _post(httpd, "/api/action", {"action": "undo"})
    assert code == 200 and "ld = 25.5" in (root / "cases/cyl/case.toml").read_text(encoding="utf-8")
    kinds = [e["kind"] for e in session.events(w)["events"]]
    assert kinds == ["edit", "undo"]


def test_page_buttons_start_stages_through_the_tools_and_notes_reach_the_agent(page):
    httpd, tb, root, w = page
    assert _post(httpd, "/api/action", {"action": "look"})[0] == 200
    code, out = _post(httpd, "/api/action", {"action": "refine", "d": 16, "duration": 12})
    assert code == 200 and out["job"] == "job-0011-refine"
    assert ("refine", "cases/cyl/case.toml", 16, 12.0, "refine") in tb.calls
    assert _post(httpd, "/api/action", {"action": "refine", "d": 16, "duration": -1})[0] == 400
    assert _post(httpd, "/api/action", {"action": "certify"})[0] == 200
    assert _post(httpd, "/api/action", {"action": "output", "output": {"history_dt": "0.2"}})[0] == 200
    assert ladder.output_settings(w)["history_dt"] == 0.2
    assert _post(httpd, "/api/action", {"action": "note", "text": "use a longer box"})[0] == 200
    assert _post(httpd, "/api/action", {"action": "stop_here"})[0] == 200
    ev = session.events(w, 0)
    assert [e["kind"] for e in ev["events"]] == ["start", "start", "start", "output", "note", "stop_here"]
    assert ev["events"][4]["text"] == "use a longer box" and all(e["source"] == "page" for e in ev["events"])
    assert [e["kind"] for e in session.events(w, ev["last"] - 1)["events"]] == ["stop_here"]
    assert (w / "session" / "notes.jsonl").read_text(encoding="utf-8").count("longer box") == 1
    assert run_page.state(w, root)["ladder"]["stopped_here"]["kind"] == "stop_here"


def test_stop_from_the_page_is_logged(page):
    httpd, tb, root, w = page
    _stage_job(w, "job-0003-refine", "refine", {"target": "cases/cyl/case.toml"}, None, [], running=True)
    host = f"127.0.0.1:{httpd.server_address[1]}"
    c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
    c.request("POST", "/api/stop?job=job-0003-refine", headers={"Host": host, "Origin": f"http://{host}",
                                                               "X-FluidCraft-Token": "T0K"})
    r = c.getresponse()
    r.read()
    assert [e["kind"] for e in session.events(w)["events"]] == ["stop"]


def test_every_action_needs_the_token_the_origin_and_a_small_json_body(page):
    httpd, tb, root, w = page
    body = {"action": "note", "text": "x"}
    assert _post(httpd, "/api/action", body, token=None)[0] == 403
    assert _post(httpd, "/api/action", body, token="wrong")[0] == 403
    assert _post(httpd, "/api/action", body, origin="http://evil.example")[0] == 403
    assert _post(httpd, "/api/action", body, ctype="text/plain")[0] == 415
    assert _post(httpd, "/api/action", b"{" + b" " * 40000 + b"}")[0] == 413
    assert _post(httpd, "/api/action", b"[1]")[0] == 400
    assert _post(httpd, "/api/action", {"action": "shell", "cmd": "ls"})[0] == 400
    assert _post(httpd, "/api/action", {"action": "note", "text": "y" * 3000})[0] == 400
    assert session.events(w)["events"] == []
    # a page server without a job runner has no buttons
    bare, _ = run_page.serve(w, root, 0, token="T0K")
    try:
        assert _post(bare, "/api/action", body)[0] == 501
    finally:
        bare.shutdown()


def test_hostile_notes_labels_and_form_values_do_not_inject_script(page):
    import subprocess

    from test_run_page import _browser

    httpd, tb, root, w = page
    session.log(w, "page", "note", text="<img src=x onerror=window.HIT=1><script>window.HIT=2</script>")
    hist = w / "job-0002-refine" / "frames" / "history.json"
    doc = json.loads(hist.read_text(encoding="utf-8"))
    doc["series"][0]["label"] = "\"><img src=x onerror=window.HIT=3>"
    hist.write_text(json.dumps(doc), encoding="utf-8")
    assert "esc(e.text)" in run_page.PAGE and "esc(x.name)" in run_page.PAGE and "esc(x.doc)" in run_page.PAGE
    assert "confirm(" not in run_page.PAGE and "alert(" not in run_page.PAGE      # buttons ask on the page itself
    browser = _browser()
    if browser is None:
        pytest.skip("no headless browser here (the static checks above ran)")
    dom = subprocess.run([browser, "--headless=new", "--disable-gpu", "--virtual-time-budget=5000", "--dump-dom",
                          httpd.run_page_url], capture_output=True, text=True, encoding="utf-8", timeout=120).stdout
    assert "Numbers per stage" in dom and 'data-knob="ld"' in dom
    from html.parser import HTMLParser

    found = {"scripts": 0, "handlers": []}

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            found["scripts"] += tag == "script"
            found["handlers"] += [(tag, k) for k, _ in attrs if k.lower().startswith("on")]

    P().feed(dom)
    assert found["scripts"] == 1 and found["handlers"] == []


# ----------------------------------------------------------------------------------------------------- the tools

def test_refine_starts_from_the_last_state_and_session_events_reads_the_page(tmp_path):
    from fluidcraft.agent.tools import TOOL_LEVELS, Toolbox

    root = _root(tmp_path)
    tb = Toolbox(root=root, workdir=tmp_path / "jobs")
    w = tb.jobs.workdir
    w.mkdir(parents=True, exist_ok=True)
    assert TOOL_LEVELS["refine"] == 0 and TOOL_LEVELS["session_events"] == 0
    with pytest.raises(ValueError, match="no saved state"):
        tb._refine("cases/cyl/case.toml", 16, 12.0, None, None, 0)
    _stage_job(w, "job-0001-look", "look", {"target": "cases/cyl/case.toml"}, {"stage": "first_look", "passed": True}, [])
    (w / "job-0001-look" / "state.npz").write_bytes(b"x")
    seen = []
    tb._stage = lambda tool, words, args, wait: seen.append((tool, words, args)) or {"job_id": "job-0002-refine"}
    ladder.save_output(w, {"history_dt": 0.12})
    out = tb.refine("cases/cyl/case.toml", 16, 12.0)
    tool, words, args = seen[0]
    assert tool == "refine" and words[:6] == ["refine", "cases/cyl/case.toml", "--resolution", "16", "--duration", "12.0"]
    assert "--from" in words and words[words.index("--from") + 1].endswith("job-0001-look/state.npz")
    assert words[words.index("--history-dt") + 1] == "0.12" and args["from"] == "job-0001-look"
    tb.look("cases/cyl/case.toml", history_dt=0.3)
    assert seen[1][1][-2:] == ["--history-dt", "0.3"]
    session.log(w, "page", "note", text="hello")
    ev = tb.session_events(0)
    assert [(e["source"], e["kind"]) for e in ev["events"]] == [("agent", "start"), ("agent", "start"),
                                                                ("page", "note")]
    assert out["job_id"] == "job-0002-refine"


# ------------------------------------------------------------------------------------------------- the review

def _saved_state(path: Path, re: float = 100.0, configuration: str = "fixed", t: float = 60.0, box=None):
    meta = {"case": "B18", "box": box or {"lu": 10.0, "ld": 25.5, "height": 20.0}, "body": {"cylinder": 1.0},
            "cells_per_length": 8, "re": re, "configuration": configuration}
    np.savez(path, meta=np.asarray(json.dumps(meta)), t=np.asarray(t), u0=np.zeros((4, 4)), u1=np.zeros((4, 4)),
             h=np.asarray(0.125), ghost=np.asarray([1, 1]), shape=np.asarray([4, 4]))
    return path


def _finished(w: Path, jid: str, tool: str, passed=True, exit_code=0, state=True, running=False):
    d = _stage_job(w, jid, tool, {"target": "cases/cyl/case.toml"}, {"stage": "first_look", "passed": passed}, [],
                   running=running)
    if not running and exit_code != 0:
        (d / "exit.json").write_text(json.dumps({"exit_code": exit_code, "ended": time.time()}), encoding="utf-8")
    if state:
        _saved_state(d / "state.npz")
    return d


def test_review_2_3_only_a_finished_passed_stage_is_a_start(tmp_path):
    from fluidcraft.agent.tools import Toolbox

    root = _root(tmp_path)
    tb = Toolbox(root=root, workdir=tmp_path / "jobs")
    w = tb.jobs.workdir
    _finished(w, "job-0001-look", "look", passed=False)                 # diverged: its state is no start
    _finished(w, "job-0002-look", "look", exit_code=1)                  # failed
    _finished(w, "job-0003-look", "look", running=True)                 # a running job's checkpoint
    for running in (False, True):
        assert tb._last_state("cases/cyl/case.toml", None) is None
    assert tb._last_state("cases/cyl/case.toml", None, running=True).parent.name == "job-0003-look"   # extend waits
    _finished(w, "job-0004-look", "look")
    assert tb._last_state("cases/cyl/case.toml", None).parent.name == "job-0004-look"


def test_review_2_a_diverged_b18_run_leaves_no_state(tmp_path, monkeypatch):
    from fluidcraft.cases.bodies import cylinder_re100_2d

    setup = cylinder_re100_2d.configure("fixed", 4, lu=4.0, ld=8.0, height=8.0)
    monkeypatch.setenv("FLUIDCRAFT_STATE_OUT", str(tmp_path / "state.npz"))
    monkeypatch.delenv("FLUIDCRAFT_FRAMES", raising=False)

    def nan_march(state, runner, steps, chunk, rows, *a, **k):
        u = tuple(c * np.nan for c in state[0])
        rows.append(np.full((1, len(cylinder_re100_2d.COLUMNS)), np.nan))
        return (u,) + tuple(state[1:]), 1, 0.0, False

    monkeypatch.setattr(cylinder_re100_2d, "march", nan_march)
    sim = cylinder_re100_2d.simulate(setup, t_fixed=0.5, t_free=0.0, chunk=10, snapshot=False)
    assert not sim["finite"] and not (tmp_path / "state.npz").exists() and "not finite" in sim["save_error"]


def test_review_4_another_reynolds_number_is_refused_not_called_grid_error(tmp_path, monkeypatch):
    from fluidcraft import restart
    from fluidcraft.cases.bodies import cylinder_re100_2d

    meta = {"case": "B18", "box": {"lu": 10.0}, "body": {"cylinder": 1.0}, "re": 100.0, "configuration": "fixed"}
    restart.check_same_case(meta, "B18", {"lu": 10.0}, {"cylinder": 1.0}, {"re": 100.0, "configuration": "fixed"})
    with pytest.raises(restart.RestartMismatch, match="not be a grid error"):
        restart.check_same_case(meta, "B18", {"lu": 10.0}, {"cylinder": 1.0}, {"re": 150.0})
    state = _saved_state(tmp_path / "s.npz", re=100.0)
    called = []
    monkeypatch.setattr(cylinder_re100_2d, "simulate", lambda *a, **k: called.append(1))
    with pytest.raises(restart.RestartMismatch, match="re = 100"):
        cylinder_re100_2d.refine({"re": 150.0}, 16, 5.0, str(state))
    assert called == [] and "FLUIDCRAFT_INIT_FROM" not in __import__("os").environ


def test_review_5_an_extension_does_not_wait_for_a_lost_look(tmp_path):
    w = tmp_path / "jobs"
    d = _finished(w, "job-0001-look", "look", running=True)
    rec = json.loads((d / "job.json").read_text(encoding="utf-8"))
    (d / "job.json").write_text(json.dumps(dict(rec, status="lost")), encoding="utf-8")
    with pytest.raises(ValueError, match="without recording its end"):
        ladder.wait_for_state(d / "state.npz", poll=0.01, grace=0.05)
    (d / "exit.json").write_text(json.dumps({"exit_code": 0, "ended": time.time()}), encoding="utf-8")
    (d / "result.json").write_text(json.dumps({"passed": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="did not end well"):
        ladder.wait_for_state(d / "state.npz", poll=0.01)


def test_review_6_b22_explicit_restarts_keep_the_recorded_path(tmp_path, monkeypatch):
    from fluidcraft import restart
    from fluidcraft.cases.flows import sphere_3d

    class Legacy(Exception):
        pass

    class New(Exception):
        pass

    def legacy(*a, **k):
        raise Legacy

    def new(*a, **k):
        raise New

    monkeypatch.setattr(sphere_3d, "interpolate_state", legacy)
    monkeypatch.setattr(restart, "load", new)
    monkeypatch.delenv("FLUIDCRAFT_INIT_FROM", raising=False)
    with pytest.raises(Legacy):                       # the argument: interpolate_state, as recorded
        sphere_3d.simulate(8, 100.0, 1.0, init_from=str(tmp_path / "old.npz"))
    monkeypatch.setenv("FLUIDCRAFT_INIT_FROM", str(tmp_path / "new.npz"))
    with pytest.raises(New):                          # the variable (the ladder): the checked restart
        sphere_3d.simulate(8, 100.0, 1.0)


def test_review_7_live_history_is_even_with_midpoint_times(tmp_path, monkeypatch):
    from fluidcraft import frames
    from fluidcraft.cases.bodies import cylinder_re100_2d

    got = []

    class Fake:
        history_dt = duration = None

        def record(self, t, **v):
            got.append(round(t, 9))

        def due(self, *a, **k):
            return False

        def close(self):
            pass

    monkeypatch.setenv("FLUIDCRAFT_FRAMES", str(tmp_path / "f"))
    monkeypatch.setenv("FLUIDCRAFT_HISTORY_DT", "0.1")
    monkeypatch.setattr(frames.Frames, "from_env", classmethod(lambda cls, *a, **k: Fake()))
    setup = cylinder_re100_2d.configure("fixed", 4, lu=4.0, ld=8.0, height=8.0)
    dt = 0.05
    watch = cylinder_re100_2d._watch(setup, "x", 100, dt)
    rows = np.zeros((7, len(cylinder_re100_2d.COLUMNS)))
    watch(None, 7, False, rows)                       # steps 1..7: thin 2 -> steps 2, 4, 6 only
    watch(None, 14, False, rows)                      # steps 8..14 -> 8, 10, 12, 14
    assert got == [round((k - 0.5) * dt, 9) for k in (2, 4, 6, 8, 10, 12, 14)]


def test_review_8_10_exact_duration_and_no_leftover_restart_variable(tmp_path, monkeypatch):
    import os

    from fluidcraft.cases.bodies import cylinder_re100_2d

    state = _saved_state(tmp_path / "s.npz")
    seen = {}

    def fake(setup, **k):
        seen["env"] = os.environ.get("FLUIDCRAFT_INIT_FROM")
        n = 4
        return {"history": np.zeros((n, len(cylinder_re100_2d.COLUMNS))), "t_start": 60.0, "steps_fixed": n,
                "seconds": {"fixed": 0.1}, "compile_seconds": {}, "wall_seconds": 0.2, "finite": True,
                "saved_to": None}

    monkeypatch.setattr(cylinder_re100_2d, "simulate", fake)
    monkeypatch.delenv("FLUIDCRAFT_INIT_FROM", raising=False)
    rep = cylinder_re100_2d.refine(None, 16, 12.345678912, str(state))
    assert seen["env"] == str(state) and "FLUIDCRAFT_INIT_FROM" not in os.environ and rep["state"] is None
    assert ladder.output_flags({"history_dt": 0.123456789}) == ["--history-dt", "0.123456789"]


def test_review_9_page_starts_take_exact_numbers_once(page):
    httpd, tb, root, w = page
    for bad in ({"d": 16.9, "duration": 5}, {"d": True, "duration": 5}, {"d": 16, "duration": 1e400},
                {"d": 16, "duration": "5"}, {"d": 4000, "duration": 5}):
        assert _post(httpd, "/api/action", dict(bad, action="refine"))[0] == 400
    _stage_job(w, "job-0003-look", "look", {"target": "cases/cyl/case.toml"}, None, [], running=True)
    code, out = _post(httpd, "/api/action", {"action": "refine", "d": 16, "duration": 5})
    assert code == 409 and "job-0003-look" in out["error"]
    assert _post(httpd, "/api/action", {"action": "look"})[0] == 409
    assert _post(httpd, "/api/action", {"action": "extend", "d": 8, "duration": 5})[0] == 200   # waits for the look
    assert [c[0] for c in tb.calls].count("refine") == 1


def test_review_1_a_second_page_beside_a_live_server_is_read_only(tmp_path):
    import subprocess
    import sys

    w = tmp_path / "jobs"
    assert session.owner(w) is None
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        w.mkdir()
        (w / session.OWNER).write_text(json.dumps({"pid": p.pid, "what": "fluidcraft session"}), encoding="utf-8")
        assert session.owner(w)["what"] == "fluidcraft session"
        httpd, _ = run_page.serve(w, tmp_path, 0, token="T0K")
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            c.request("GET", "/api/state?token=T0K")
            assert json.loads(c.getresponse().read())["read_only"] is True
        finally:
            httpd.shutdown()
    finally:
        p.kill()
        p.wait()
    assert session.owner(w) is None                   # that process is gone: a page may run jobs again
    session.claim(w, "fluidcraft runs serve")
    assert session.owner(w) is None                   # this process itself
    assert "Read-only" in run_page.PAGE
