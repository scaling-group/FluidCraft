"""``fluidcraft plan`` and the tool ``plan``: the stages of a change, the expected time of each and the total, the
stage history of a machine, the coarse probe, and the expected duration, ETA and progress of a running job.

The three tasks of the agent trial are planned from their final files; the ranges must cover the wall times the
agents took (level 1: 36.7 min, level 2: 86.3 min, level 3: 45.4 min)."""

import json
import sys
from pathlib import Path

import pytest

from fluidcraft.agent import tools
from fluidcraft.agent.jobs import Jobs
from fluidcraft.harness import plan

ROOT = Path(__file__).resolve().parents[2]


def _sphere_case(tmp_path, extra_knobs="", run="") -> Path:
    p = tmp_path / "cases" / "sphere-115" / "case.toml"
    p.parent.mkdir(parents=True)
    p.write_text('[case]\nanchor = "sphere-re100-3d"\nlevel = 1\n\n[knobs]\nreference_length = "body"\n'
                 f'{extra_knobs}\n[geometry]\nprogram = "sphere3d"\nparams = {{ diameter = 1.15 }}\n{run}',
                 encoding="utf-8")
    return p


def test_level_1_stages_in_order_with_estimates(tmp_path):
    spec = _sphere_case(tmp_path, 'd = [16, 24, 32]\nwalls = ["shift"]\n', "\n[run]\nquick = false\n")
    p = plan.plan(1, spec_path=spec)
    assert [r["stage"] for r in p["stages"]] == ["geometry_check", "first_look", "certify_quick", "certify_full",
                                                 "gate_l1", "session"]
    for r in p["stages"]:
        assert r["estimate_s"] > 0 and r["range_s"][0] <= r["estimate_s"] <= r["range_s"][1] and r["basis"]
    look = p["stages"][1]
    assert "first look" in look["basis"] and look["runs"][0]["label"].startswith("first look")
    assert look["estimate_s"] < p["stages"][3]["estimate_s"] / 5          # far shorter than the ladder
    full = p["stages"][3]
    assert full["basis"].startswith("cost model") and len(full["runs"]) == 3
    assert [x["steps"] for x in full["runs"]] == [1600, 2400, 3200]
    lo, hi = p["total"]["range_s"]
    first = look["estimate_s"]
    assert lo - 0.85 * first <= 36.7 * 60 <= hi          # L1-r5 took 36.7 minutes (it had no first look)
    assert p["message"].startswith("expected ") and "min" in p["message"]


def test_both_wall_variants_double_the_ladder(tmp_path):
    one = plan.plan(1, spec_path=_sphere_case(tmp_path / "a", 'walls = ["shift"]\n'))
    two = plan.plan(1, spec_path=_sphere_case(tmp_path / "b"))
    f1 = next(r for r in one["stages"] if r["stage"] == "certify_full")["estimate_s"]
    f2 = next(r for r in two["stages"] if r["stage"] == "certify_full")["estimate_s"]
    assert 1.8 < f2 / f1 < 2.1
    # the recorded full runs: 1662 s (wall shift only) and 3190 s (both variants)
    assert 0.85 * f1 <= 1662.5 <= 1.35 * f1 and 0.85 * f2 <= 3190.3 <= 1.35 * f2


def test_levels_2_and_3_cover_the_trial(tmp_path):
    p2 = plan.plan(2, compose="cases/l2-sphere-heat/compose.toml")
    assert [r["stage"] for r in p2["stages"]] == ["compose_check", "compose_gate_regress", "gate_l2", "session"]
    assert p2["total"]["range_s"][0] <= 86.3 * 60 <= p2["total"]["range_s"][1]
    p3 = plan.plan(3, operator="quick-minmod", gpus=1)
    assert [r["stage"] for r in p3["stages"]] == ["operator_gate", "full_suite", "gate_l3", "session"]
    # L3-r2 without the suite (45.4 min) plus a fresh tree's one-GPU suite (6.3 h measured, cold cache)
    lo, hi = p3["total"]["range_s"]
    assert lo <= 45.4 * 60 + 5.4 * 3600 and 45.4 * 60 + 7.5 * 3600 <= hi
    suite = next(r for r in p3["stages"] if r["stage"] == "full_suite")
    assert "fresh tree" in suite["basis"] and "cold JAX cache" in suite["basis"]
    assert any("run_suite" in n for n in p3["notes"]) and not any("not reachable" in n for n in p3["notes"])
    p3b = plan.plan(3, operator="quick-minmod", gpus=2)
    suite1 = next(r for r in p3["stages"] if r["stage"] == "full_suite")
    suite2 = next(r for r in p3b["stages"] if r["stage"] == "full_suite")
    assert abs(suite2["estimate_s"] - 1.15 * suite1["estimate_s"] / 2) < 1.0 and "2 GPUs" in suite2["basis"]


def test_stage_of_maps_the_commands():
    assert plan.stage_of("gate", ["-m", "x", "gate", "--scope", "compose"]) == "gate_l2"
    assert plan.stage_of("gate", ["-m", "x", "gate", "--level", "2"]) == "gate_l2"     # rows recorded before --scope
    assert plan.stage_of("certify", ["certify", "sphere_3d.run", "--quick"]) == "certify_quick"
    assert plan.stage_of("certify", ["certify", "--spec", "c.toml"], {"mode": "full"}) == "certify_full"
    assert plan.stage_of("certify", ["certify", "--report", "r.json"]) is None
    assert plan.stage_of("compose_gate", ["compose", "gate", "c.toml", "--regress"]) == "compose_gate_regress"
    assert plan.stage_of("operator_gate", ["operator", "gate", "x"]) == "operator_gate"
    assert plan.stage_of("operator_gate", ["operator", "gate", "x", "--stages", "ref.order"]) is None


def test_the_history_of_this_machine_wins(tmp_path):
    for s in (600.0, 640.0):
        plan.record(tmp_path, "gate", ["gate", "--scope", "spec"], s, 0)
    hist = plan.history(tmp_path)
    assert [h["stage"] for h in hist] == ["gate_l1", "gate_l1"]
    est = plan.estimate("gate_l1", None, hist)
    assert est["basis"] == "measured 2 runs here" and est["estimate_s"] == 620.0
    assert plan.estimate("gate_l2", None, hist)["basis"].startswith("recorded")


def test_a_probe_rescales_the_cost_model(tmp_path):
    spec = _sphere_case(tmp_path, 'walls = ["shift"]\n')
    base = plan.plan(1, spec_path=spec)
    slow = {"rows": [{"cell_count": 266616, "ns_per_cell_step": 2 * 37.33}]}
    probed = plan.plan(1, spec_path=spec, probe_report=slow)
    f0 = next(r for r in base["stages"] if r["stage"] == "certify_full")
    f1 = next(r for r in probed["stages"] if r["stage"] == "certify_full")
    assert probed["probe_factor"] == pytest.approx(2.0)
    assert f1["basis"].startswith("coarse probe") and f1["estimate_s"] > 1.6 * f0["estimate_s"]
    none = plan.plan(1, spec_path=spec, probe_report={"rows": []})
    assert none["probe_factor"] is None and any(n.startswith("probe:") for n in none["notes"])


def test_the_plan_tool_plans(tmp_path):
    box = tools.Toolbox(root=ROOT, workdir=tmp_path / "jobs", level=0)
    assert "plan" in box.tools()
    p = box.plan("operator", operator="quick-minmod")
    assert p["schema"] == "fluidcraft-plan/1" and p["message"].startswith("expected")


SLEEP_PRINT = ("import sys, time, json\n"
               "sys.stderr.write('gate: gate geom.trace\\n'); sys.stderr.write('step 3/12\\n'); sys.stderr.flush()\n"
               "time.sleep(float(sys.argv[1])); print(json.dumps({'ok': True}))\n")


def test_a_job_carries_its_expected_time_progress_and_history(tmp_path):
    jobs = Jobs(tmp_path / "jobs", ROOT)
    job = jobs.submit("compose_check", ["-c", SLEEP_PRINT, "1.5"], {}, "fluidcraft compose check c.toml")
    import time
    time.sleep(0.8)
    st = jobs.status(job["id"])
    assert st["expected"]["stage"] == "compose_check" and st["expected"]["basis"].startswith("recorded")
    if st["status"] == "running":
        assert "eta_s" in st
        assert st.get("progress", {}).get("gate") == "geom.trace"
        assert st["progress"]["step"] == 3 and st["progress"]["of"] == 12
    jobs.wait(job["id"], 60)
    jobs.status(job["id"])
    jobs.status(job["id"])                             # recorded once
    hist = plan.history(tmp_path / "jobs")
    assert [h["stage"] for h in hist] == ["compose_check"] and hist[0]["seconds"] > 1.0


def test_a_run_past_its_upper_estimate_says_so(tmp_path, monkeypatch):
    jobs = Jobs(tmp_path / "jobs", ROOT)
    monkeypatch.setattr(plan, "estimate", lambda *a, **k: {"estimate_s": 0.2, "range_s": [0.1, 0.3],
                                                             "basis": "test"})
    job = jobs.submit("compose_check", ["-c", "import time; time.sleep(3)"], {}, "fluidcraft compose check c.toml")
    import time
    time.sleep(1.5)
    st = jobs.status(job["id"])
    assert "past the upper estimate" in st["over_estimate"] and "report this to the user" in st["over_estimate"]
    jobs.cancel(job["id"])
