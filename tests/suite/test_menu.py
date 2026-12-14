"""The experiment design's resolution (``fluidcraft design``, the agent tools ``design`` and ``run_design``, the run page's
Options): accuracy from the validation case against published ranges, times of the whole plan, the front, the
validated box written into the case file and the first look and the chosen grid started in one go."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fluidcraft.agent import session
from fluidcraft.harness import ladder, menu

CASE = """# a cylinder for the options
[case]
anchor = "cylinder-re100-2d"
level = 1

[knobs]
lu = 10.0
ld = 25.5
height = 20.0
"""

ANCHOR = {
    "catalogue": "cylinder-re100-2d", "title": "test anchor",
    "settings": {"lu": 20.0, "ld": 25.5, "height": 80.0, "re": 100.0},
    "unit": "D/h",
    "quantities": {"St": {"label": "Strouhal number", "range": [0.162, 0.167], "sources": ["a"]},
                   "C_D": {"label": "mean drag coefficient", "range": [1.325, 1.34], "sources": ["b"]}},
    "ladder": [{"d": 8, "St": 0.1625, "C_D": 1.46, "cells": 232960, "ms_per_step": 2.0},
               {"d": 12, "St": 0.1700, "C_D": 1.50, "cells": 524160, "ms_per_step": 5.0},
               {"d": 16, "St": 0.1666, "C_D": 1.33, "cells": 931840, "ms_per_step": 10.0}],
}


@pytest.fixture
def anchored(monkeypatch):
    monkeypatch.setattr(menu, "anchors", lambda: {"cylinder_re100_2d.run": json.loads(json.dumps(ANCHOR))})


def _root(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "cases" / "cyl").mkdir(parents=True)
    (root / "cases" / "cyl" / "case.toml").write_text(CASE, encoding="utf-8")
    return root


def test_deviation_is_zero_inside_and_relative_to_the_nearer_end():
    assert menu.deviation(1.33, 1.325, 1.34) == 0.0
    assert menu.deviation(1.30, 1.325, 1.34) == pytest.approx(-0.025 / 1.325)
    assert menu.deviation(1.40, 1.325, 1.34) == pytest.approx(0.06 / 1.34)


def test_the_recorded_anchor_names_its_sources_and_runs():
    a = menu.anchor("cylinder_re100_2d.run")
    assert a["catalogue"] == "cylinder-re100-2d" and all(len(q["sources"]) >= 1 for q in a["quantities"].values())
    assert all(r.get("cells") and r.get("ms_per_step") for r in a["ladder"]) and menu.anchor("schaefer_turek_2d.run") is None
    assert [r["d"] for r in a["ladder"]] == [8, 12, 16, 24, 32]


def test_the_design_keeps_the_users_box_and_recommends_the_coarsest_accurate_grid(anchored):
    m = menu.design("cylinder_re100_2d.run", None, [], look_estimate_s=60.0)
    rows = {r["d"]: r for r in m["resolutions"]}
    # D/h 16 is the only grid within 1% of every range: recommended; the box is the user's, its difference is said
    assert m["recommended"]["d"] == 16 and rows[16]["recommended"] and not rows[8]["recommended"]
    assert m["box_differs"] == {"lu": [10.0, 20.0], "height": [20.0, 80.0]}
    look = ladder.staged("cylinder_re100_2d.run")["grid"](ladder.values("cylinder_re100_2d.run", None), 8)
    assert rows[8]["plan"][0]["cells"] == look["cells"]           # times for the user's own box
    assert rows[16]["plan"][-1]["stage"] == "refine" and rows[16]["set"] == {"d": [16]}
    w = menu.words(m)
    assert "Recommended resolution: D/h 16" in w and "holds less well" in w and "Other resolutions" in w


def test_without_an_accurate_grid_the_most_accurate_one_is_recommended(anchored, monkeypatch):
    a = json.loads(json.dumps(ANCHOR))
    a["ladder"][2]["C_D"] = 1.36                                    # 1.5% above: no grid within 1%
    monkeypatch.setattr(menu, "anchors", lambda: {"cylinder_re100_2d.run": a})
    m = menu.design("cylinder_re100_2d.run", None, [], look_estimate_s=60.0)
    assert m["recommended"]["d"] == 16 and "no grid" in m["recommended"]["why"]


def test_a_first_look_of_the_case_counts_and_times_come_from_it(anchored):
    vals = ladder.values("cylinder_re100_2d.run", None)
    g = ladder.staged("cylinder_re100_2d.run")["grid"](vals, 8)
    other = {"stage": "first_look", "cells": 51200, "d": 8, "ns_per_cell_step": 400.0, "startup_s": 20.0}
    m = menu.design("cylinder_re100_2d.run", None, [other])
    assert not m["first_look_done"] and m["basis"] == "measured here by the first look"
    mine = dict(other, cells=g["cells"], stats={"period": 6.0})
    m = menu.design("cylinder_re100_2d.run", None, [mine])
    assert m["first_look_done"] and all(len(r["plan"]) == 1 for r in m["resolutions"])
    assert m["resolutions"][0]["plan"][0]["duration"] == 18.0     # three periods of the measured 6 D/U


def test_the_physics_stays_the_users_and_the_factor_of_three_is_said(anchored):
    m = menu.design("cylinder_re100_2d.run", {"re": 150.0}, [], look_estimate_s=60.0)
    assert m["physics_differs"] == {"re": [150.0, 100.0]} and m["physics_within"]
    assert "within a factor of 3" in menu.words(m)
    m = menu.design("cylinder_re100_2d.run", {"re": 10.0}, [], look_estimate_s=60.0)
    assert not m["physics_within"] and "guide only" in menu.words(m)


def test_run_design_writes_the_resolution_keeps_the_box_and_starts_the_look_then_the_grid(tmp_path, anchored):
    from fluidcraft.agent.tools import TOOL_LEVELS, Toolbox

    assert TOOL_LEVELS["design"] == 0 and TOOL_LEVELS["run_design"] == 0
    root = _root(tmp_path)
    tb = Toolbox(root=root, workdir=tmp_path / "jobs")
    tb.jobs.workdir.mkdir(parents=True, exist_ok=True)
    started = []
    tb._preview = lambda target: {"preview": 2}
    tb._look = lambda target, wait, output=None: started.append(("look", target)) or {"job_id": "job-0001-look"}

    def refine(target, d, duration, from_job, stage, wait, output=None, chain=False):
        started.append(("refine", target, d, duration, stage, chain))
        return {"job_id": "job-0002-refine"}

    tb._refine = refine
    with pytest.raises(ValueError, match="case.toml"):
        tb.run_design("cylinder-re100-2d")
    with pytest.raises(ValueError, match="no resolution"):
        tb.run_design("cases/cyl/case.toml", 20)
    out = tb.run_design("cases/cyl/case.toml")                    # the recommended resolution
    text = (root / "cases" / "cyl" / "case.toml").read_text(encoding="utf-8")
    assert "lu = 10.0" in text and "height = 20.0" in text           # the user's box is kept
    assert "d = [16]" in text.replace('"', "")
    assert started[0] == ("look", "cases/cyl/case.toml")
    assert started[1][:3] == ("refine", "cases/cyl/case.toml", 16) and started[1][5]
    assert out["jobs"] == ["job-0001-look", "job-0002-refine"] and out["d"] == 16
    kinds = [e["kind"] for e in session.events(tb.jobs.workdir, 0)["events"]]
    assert kinds == ["edit", "run_design"]


# ---- validation cases run in one go per grid (plan "run"): the recorded ladders of our own validation runs


OSC = """[case]
anchor = "oscillating-cylinder-2d"
level = 1

[knobs]
d = [16]
"""


def test_the_recorded_run_anchors_are_our_validation_runs():
    from fluidcraft.harness import catalogue

    for cid, bench in (("sphere-re100-3d", "sphere_3d.run"), ("oscillating-cylinder-2d", "oscillating_cylinder_2d.run")):
        key = menu.by_catalogue()[cid]
        a = menu.anchors()[key]
        assert a["bench"] == bench and a["plan"] == "run"
        assert catalogue.is_judged(next(e for e in catalogue.cases() if e["id"] == cid))
        assert all(q["sources"] and q["range"][0] < q["range"][1] for q in a["quantities"].values())
        assert all(r["set"] and r["cells"] and r["steps"] and r["ms_per_step"] for r in a["ladder"])
        assert all(set(a["quantities"]) <= set(r) for r in a["ladder"])
    assert menu.anchor("sphere_3d.run", {"re": 120.0})["catalogue"] == "sphere-re100-3d"


def test_one_go_designs_have_the_grids_with_their_times_and_accuracy(monkeypatch):
    from fluidcraft.harness import plan as plan_mod

    monkeypatch.setattr(plan_mod, "machine_factor", lambda tier=None: (2.0, "test"))
    m = menu.design("oscillating_cylinder_2d.run", {"d": [16]}, [])
    assert m["plan_kind"] == "run" and [r["d"] for r in m["resolutions"]] == [16, 32, 64, 128]
    a = m["resolutions"][0]
    assert a["estimate_s"] == pytest.approx(menu.STARTUP_S + 2.0 * 8280 * 3.70 / 1000, rel=1e-3)
    assert a["set"] == {"d": [16]} and a["plan"][0]["stage"] == "run" and m["current"] == 16
    assert m["recommended"]["d"] == 64                               # the coarsest within 1%
    assert m["numerics"] == {"shift": True, "conv": "central"} and not m["box_differs"]
    m2 = menu.design("oscillating_cylinder_2d.run", {"d": [16]}, [], runs_here=[{"d": 16, "seconds": 120.0}])
    assert not m2["rough"] and m2["resolutions"][0]["done"]
    assert m2["resolutions"][0]["estimate_s"] == pytest.approx(120.0, rel=1e-3)


def test_run_design_of_a_one_go_case_writes_resolution_and_validated_numerics(tmp_path, monkeypatch):
    from fluidcraft.agent.tools import Toolbox
    from fluidcraft.harness import plan as plan_mod

    monkeypatch.setattr(plan_mod, "machine_factor", lambda tier=None: (1.0, "test"))
    root = tmp_path / "repo"
    (root / "cases" / "osc").mkdir(parents=True)
    (root / "cases" / "osc" / "case.toml").write_text(OSC, encoding="utf-8")
    tb = Toolbox(root=root, workdir=tmp_path / "jobs")
    tb.jobs.workdir.mkdir(parents=True, exist_ok=True)
    tb._preview = lambda target: {"preview": 1}
    runs = []
    tb.score = lambda **kw: runs.append(kw) or {"job_id": "job-0001-score"}
    out = tb.run_design("cases/osc/case.toml", 32)
    text = (root / "cases" / "osc" / "case.toml").read_text(encoding="utf-8").replace('"', "")
    assert "d = [32]" in text and "shift = true" in text and "conv = central" in text
    assert runs == [{"spec": "cases/osc/case.toml", "quick": False, "convection": "central", "wait_seconds": 0}]
    assert out["jobs"] == ["job-0001-score"] and out["d"] == 32
    kinds = [e["kind"] for e in session.events(tb.jobs.workdir, 0)["events"]]
    assert kinds == ["edit", "run_design"]
