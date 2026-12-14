"""The validation cases run in one go per grid through ``fluidcraft score --spec``: the heated cylinder (heated_cylinder_2d.run), the
lid-driven cavity (lid_driven_cavity_2d.run), the differentially heated cavity (cavity_natural_convection_2d.run), the airfoil (naca0012_2d.run) and the cylinder at
Re 3900 with a periodic span (cylinder_re3900_3d.run). Their knobs, a quick run of each through the spec route, the anchors
recorded for them and the design of a case.toml of each (all on the CPU)."""

from __future__ import annotations

import importlib

import pytest

from fluidcraft.agent import session
from fluidcraft.harness import catalogue, knobs, ladder, menu
from fluidcraft import case_registry

from _catalogue_schema import problems

BENCHES = {"heated_cylinder_2d.run": "heated-cylinder-2d", "lid_driven_cavity_2d.run": "lid-driven-cavity-2d", "cavity_natural_convection_2d.run": "cavity-natural-convection-2d",
           "naca0012_2d.run": "naca0012-2d", "cylinder_re3900_3d.run": "cylinder-re3900-3d"}
GRID = {"heated_cylinder_2d.run": "d", "lid_driven_cavity_2d.run": "n", "cavity_natural_convection_2d.run": "n", "naca0012_2d.run": "n", "cylinder_re3900_3d.run": "nz"}

CASES = {
    "heated-cylinder-2d": ("re = 30.0\npr = 7.0\n", "heated_cylinder_2d.run", 16),
    "lid-driven-cavity-2d": ("re = 1000.0\n", "lid_driven_cavity_2d.run", 128),
    "cavity-natural-convection-2d": ("ra = 1e6\n", "cavity_natural_convection_2d.run", 128),
    "naca0012-2d": ('te = "sharp"\n', "naca0012_2d.run", 180),
    "cylinder-re3900-3d": ("re = 3900.0\n", "cylinder_re3900_3d.run", 128),
}


def _declared(bench):
    module, case = bench.split(".")
    return knobs.declaration(case_registry.module(module), case)


@pytest.fixture
def machine(monkeypatch):
    from fluidcraft.harness import plan as plan_mod

    monkeypatch.setattr(plan_mod, "machine_factor", lambda tier=None: (1.0, "test"))


def _case(tmp_path, anchor, body):
    root = tmp_path / "repo"
    (root / "cases" / "x").mkdir(parents=True)
    (root / "cases" / "x" / "case.toml").write_text(f'[case]\nanchor = "{anchor}"\nlevel = 1\n\n[knobs]\n{body}',
                                                    encoding="utf-8")
    return root


# ---- the knobs and the catalogue


@pytest.mark.parametrize("bench", sorted(BENCHES))
def test_the_cases_declare_knobs_with_one_grid_knob_and_are_in_the_catalogue(bench):
    from fluidcraft import cli

    declared = _declared(bench)
    assert declared, bench
    res = [k.name for k in declared if k.role == "resolution"]
    assert res == [GRID[bench]]
    full, quick = knobs.values(declared, None, False), knobs.values(declared, None, True)
    assert len(full[GRID[bench]]) == 1 and full[GRID[bench]] != quick[GRID[bench]]
    entry = catalogue.find(BENCHES[bench])
    assert entry["bench_case"] == bench and entry["entry"] == f"fluidcraft score {bench}" and entry["quick"]
    assert problems(entry) == [] and catalogue.is_judged(entry)
    assert bench in cli.discover_cases()


def test_the_lid_driven_cavity_entry_names_its_sources():
    e = catalogue.find("lid-driven-cavity-2d")
    assert e["status"] == "validated" and e["physics"]["family"] == "enclosure" and e["regime"]["Re"] == [100, 2500]
    sources = {s for v in e["validated"] for s in v["reference"]["sources"]}
    assert sources == {"Botella & Peyret 1998", "Erturk, Corke & Gokcol 2005", "Ghia, Ghia & Shin 1982"}


def test_the_defaults_are_the_validated_set_up():
    h3 = knobs.values(_declared("heated_cylinder_2d.run"), None, False)
    assert (h3["lu"], h3["ld"], h3["height"], h3["shift"]) == (30.5, 30.5, 61.0, True)
    assert knobs.values(_declared("cavity_natural_convection_2d.run"), None, False)["walls"] == "domain"
    with pytest.raises(ValueError, match="wall"):
        knobs.values(_declared("heated_cylinder_2d.run"), {"wall": "hot"}, False)


# ---- the recorded anchors


def test_every_new_anchor_fits_its_case():
    seen = set()
    for key, a in menu.anchors().items():
        if a.get("bench") not in BENCHES:
            continue
        seen.add(a["bench"])
        names = {k.name for k in _declared(a["bench"])}
        assert a["plan"] == "run" and a["catalogue"] == BENCHES[a["bench"]], key
        assert set(a["numerics"]) <= names and set(a.get("box") or {}) <= names, key
        assert set(a["result"]) == set(a["quantities"]), key
        for q in a["quantities"].values():
            assert q["sources"] and q["range"][0] <= q["range"][1], key
        for r in a["ladder"]:
            assert set(r["set"]) == {GRID[a["bench"]]} and r["set"][GRID[a["bench"]]] == [r["d"]], key
            assert set(a["quantities"]) <= set(r) and r["cells"] and r["steps"], key
    assert seen == set(BENCHES)
    keys = set(menu.anchors())
    assert {"heated-cylinder-2d-re20-pr0.7", "heated-cylinder-2d-re40-pr0.7", "heated-cylinder-2d-re20-pr7",
            "heated-cylinder-2d-re40-pr7", "lid-driven-cavity-2d-re100", "lid-driven-cavity-2d-re1000",
            "lid-driven-cavity-2d-re2500", "cavity-natural-convection-ra1e6", "naca0012-2d", "cylinder-re3900-3d"} <= keys


def test_the_nearest_anchor_is_chosen_by_the_physics():
    assert menu.anchor("heated_cylinder_2d.run", {"re": 25.0, "pr": 6.0, "wall": "isothermal"})["settings"]["pr"] == 7.0
    assert menu.anchor("heated_cylinder_2d.run", {"re": 18.0, "pr": 0.71})["settings"] == menu.anchors()[
        "heated-cylinder-2d-re20-pr0.7"]["settings"]
    assert menu.anchor("lid_driven_cavity_2d.run", {"re": 2000.0})["settings"]["re"] == 2500.0
    assert menu.anchor("cavity_natural_convection_2d.run", {"ra": 2e6})["settings"]["ra"] == 1e6


def test_a_point_reference_below_zero_is_measured_from_its_magnitude():
    assert menu.deviation(-0.39, -0.3885698, -0.3885698) == pytest.approx(-0.0014302 / 0.3885698)
    assert menu.deviation(-0.38, -0.3885698, -0.3885698) > 0.0


def test_the_a40_times_are_scaled_through_the_calibration_steps(machine):
    from fluidcraft.harness import cost

    a = menu.anchors()["lid-driven-cavity-2d-re1000"]
    ratio, device = menu.machine_ratio(a)
    assert device == "A40" and ratio == pytest.approx(4.35 / cost.calibration_h200()["ns_per_cell_step"])
    rows, basis, rough, kind = menu._rows_run(a, [])
    assert rough and "A40 times" in basis and kind == "run"
    assert rows[0]["estimate_s"] == pytest.approx(menu.STARTUP_S + a["ladder"][0]["seconds"] / ratio, abs=0.1)
    # a run of the case here replaces the calibration
    rows, basis, rough, _ = menu._rows_run(a, [{"d": 128, "seconds": 130.0}])
    assert not rough and "N 128 here" in basis and rows[0]["estimate_s"] == pytest.approx(130.0, abs=0.1)


# ---- the design of a case.toml of each


@pytest.mark.parametrize("anchor", sorted(CASES))
def test_the_design_of_each_example_recommends_a_grid(anchor, machine, tmp_path):
    body, bench, want = CASES[anchor]
    root = _case(tmp_path, anchor, body)
    from fluidcraft.harness.look import _target

    b, spec = _target("cases/x/case.toml", root)
    assert b == bench
    m = menu.design(b, spec, [])
    assert m["plan_kind"] == "run" and m["recommended"]["d"] == want
    assert all(r["estimate_s"] is not None or r["accuracy"]["quantities"] for r in m["resolutions"])
    w = menu.words(m)
    assert f"Recommended resolution: {m['anchor']['unit']} {want}" in w
    assert not m["box_differs"]


def test_the_shipped_example_cases_design(machine):
    from pathlib import Path

    from fluidcraft.harness.look import _target

    root = Path(__file__).resolve().parents[2]
    if not (root / "cases" / "lid-driven-cavity" / "case.toml").exists():
        pytest.skip("the example cases are not here")
    for folder, want in (("heated-cylinder-water", 16), ("lid-driven-cavity", 128), ("heated-cavity", 128),
                         ("naca0012-re1000", 180), ("cylinder-re3900", 128)):
        b, spec = _target(f"cases/{folder}/case.toml", root)
        assert menu.design(b, spec, [])["recommended"]["d"] == want, folder


@pytest.mark.parametrize("anchor", sorted(CASES))
def test_run_design_writes_the_grid_and_the_validated_numerics(anchor, machine, tmp_path):
    from fluidcraft.agent.tools import Toolbox

    body, bench, _ = CASES[anchor]
    root = _case(tmp_path, anchor, body)
    tb = Toolbox(root=root, workdir=tmp_path / "jobs")
    tb.jobs.workdir.mkdir(parents=True, exist_ok=True)
    tb._preview = lambda target: {"preview": 1}
    runs = []
    tb.score = lambda **kw: runs.append(kw) or {"job_id": "job-0001-score"}
    want = max(r["d"] for r in tb._design("cases/x/case.toml")["resolutions"])   # not the case's own grid
    out = tb.run_design("cases/x/case.toml", want)
    text = (root / "cases" / "x" / "case.toml").read_text(encoding="utf-8").replace('"', "")
    assert f"{GRID[bench]} = [{want}]" in text and "conv = quick" in text
    assert runs == [{"spec": "cases/x/case.toml", "quick": False, "convection": "quick", "wait_seconds": 0}]
    assert out["d"] == want and out["jobs"] == ["job-0001-score"]
    vals = ladder.values(bench, __import__("fluidcraft.harness.look", fromlist=["_target"])._target(
        "cases/x/case.toml", root)[1])
    anc = menu.anchor(bench, vals)
    assert all(menu._same(vals[k], v) for k, v in anc["numerics"].items())
    assert [e["kind"] for e in session.events(tb.jobs.workdir, 0)["events"]] == ["edit", "run_design"]


# ---- quick runs through the spec route (CPU, seconds)


def _check_report(bench, report):
    assert report["passed"] and report["checks"]["finite"]
    anc = [a for a in menu.anchors().values() if a.get("bench") == bench][0]
    got = menu.result_of(anc, report)
    assert set(got) == set(anc["quantities"]), (bench, got)


def test_quick_heated_cylinder_through_the_spec():
    from fluidcraft.cases.heat import heated_cylinder_2d as h3

    rep = h3.run(quick=True, spec={"re": 20.0, "pr": 7.0, "d": [8]})
    assert len(rep["rows"]) == 1 and rep["rows"][0]["prandtl"] == 7.0 and rep["rows"][0]["d_cells"] == 8.0
    assert (rep["rows"][0]["lu"], rep["rows"][0]["height"]) == (2.0, 4.0)        # the quick box
    _check_report("heated_cylinder_2d.run", rep)


def test_quick_lid_driven_cavity_through_the_spec():
    from fluidcraft.cases.flows import lid_driven_cavity_2d

    rep = lid_driven_cavity_2d.run(quick=True, spec={"re": 1000.0, "n": [16], "t": 0.5})
    assert rep["runs"][0]["config"]["n"] == 16 and rep["runs"][0]["mode"] == "fixed"
    _check_report("lid_driven_cavity_2d.run", rep)


def test_quick_heated_cavity_through_the_spec():
    from fluidcraft.cases.heat import cavity_natural_convection_2d

    rep = cavity_natural_convection_2d.run(quick=True, spec={"ra": 3e4, "n": [16]})
    assert [r["n"] for r in rep["rows"]] == [16] and rep["rows"][0]["t_end"] >= 1.0
    _check_report("cavity_natural_convection_2d.run", rep)
    assert rep["verdict"] == {"sources": [], "judged": False, "finest_steady": False, "all_finite": True}


def test_quick_airfoil_knobs_keep_the_recorded_run():
    from fluidcraft.cases.flows import naca0012_2d

    k = knobs.values(naca0012_2d.KNOBS["run"], None, True)
    assert (k["n"], k["t_end"], k["te"], k["shift"]) == ((45,), 1.0, "sharp", True)
    k = knobs.values(naca0012_2d.KNOBS["run"], None, False)
    assert (k["n"], k["t_end"]) == ((90,), naca0012_2d.T_END)
    with pytest.raises(ValueError):
        knobs.values(naca0012_2d.KNOBS["run"], {"n": [100]}, False)
    assert 360 in naca0012_2d.LEVELS


def test_airfoil_reynolds_number():
    from fluidcraft.cases.flows import naca0012_2d

    k = knobs.values(naca0012_2d.KNOBS["run"], None, False)
    assert k["re"] == 1000.0 and 1.0 / k["re"] == naca0012_2d.NU           # Re 1000 runs with the same viscosity bits
    h = 1.0 / 180
    assert naca0012_2d.fixed_dt(h, 1.0 / k["re"]) == naca0012_2d.fixed_dt(h)
    assert naca0012_2d.fixed_dt(h, 1.0 / 10000.0) == naca0012_2d.fixed_dt(h)         # CFL-limited: the same step at higher Re
    assert naca0012_2d.fixed_dt(1.0 / 45, 1.0 / 10.0)[1] > naca0012_2d.fixed_dt(1.0 / 45)[1]
    assert naca0012_2d._parse_run("n=180,re=5000") == {"n": 180, "re": 5000.0}
    assert naca0012_2d.run_name({"n": 180, "re": 5000.0}) == "xa_n180_sharp_quick_re5000"
    assert naca0012_2d.run_name({"n": 180, "re": 1000.0}) == naca0012_2d.run_name({"n": 180}) == "xa_n180_sharp_quick"
    assert menu.anchor("naca0012_2d.run", {"re": 3000.0, "te": "sharp"})["catalogue"] == "naca0012-2d"
    m = menu._physics_note({"re": 5000.0, "te": "sharp"}, menu.anchors()["naca0012-2d"])
    assert m == ({"re": [5000.0, 1000.0]}, False)


# ---- the cylinder at Re 3900


def test_cylinder_re3900_knobs_keep_the_quick_case_and_the_recorded_run():
    from fluidcraft.cases.flows import cylinder_re3900_3d

    q = knobs.values(cylinder_re3900_3d.KNOBS["run"], None, True)        # the quick case as before the knobs
    assert (q["re"], q["nz"], q["span"], q["t"], q["conv"]) == (200.0, (8,), 2.0, 1.0, "central")
    k = knobs.values(cylinder_re3900_3d.KNOBS["run"], None, False)
    assert (k["re"], k["nz"], k["t"], k["conv"], k["setup"]) == (3900.0, (96,), 300.0, None, "cpu")
    assert k["span"] == 3.141592653589793
    assert cylinder_re3900_3d.averaging_window(3900.0, 300.0) == 250.0        # the recorded window [50, 300]
    assert [n for n in (96, 128, 160, 192, 256) if cylinder_re3900_3d.coarsens_evenly(n)] == [96, 128, 192, 256]
    cylinder_re3900_3d.check_span_cells(128)
    with pytest.raises(ValueError, match="coarsens evenly"):
        cylinder_re3900_3d.check_span_cells(160)
    with pytest.raises(ValueError, match="setup"):
        knobs.values(cylinder_re3900_3d.KNOBS["run"], {"setup": "host"}, False)


def test_cylinder_re3900_design_recommends_the_most_accurate_grid(machine):
    m = menu.design("cylinder_re3900_3d.run", {"re": 3900.0}, [])
    rows = {r["d"]: r for r in m["resolutions"]}
    assert set(rows) == {96, 128} and m["recommended"]["d"] == 128
    assert "no grid of the validation case lies within 1%" in m["recommended"]["why"]
    dev = {q["key"]: q["deviation"] for q in rows[128]["accuracy"]["quantities"]}
    assert dev["minus_C_pb"] == 0.0 and dev["L_r"] == pytest.approx(1.78172 / 1.67 - 1.0)
    assert rows[128]["accuracy"]["worst"] < rows[96]["accuracy"]["worst"]
    w = menu.words(m)
    assert "Recommended resolution: nz 128" in w and "recirculation length" in w
    other = menu.design("cylinder_re3900_3d.run", {"re": 3900.0, "span": 6.0}, [])
    assert other["box_differs"] == {"span": [6.0, 3.141592653589793]}
    e = catalogue.find("cylinder-re3900-3d")
    assert e["physics"]["dim"] == 3 and e["physics"]["family"] == "bluff-body" and e["regime"]["Re"] == [3900, 3900]
    assert any("7% above the largest published value" in x for x in e["misses"])
    assert any("central scheme diverges at nz 128" in x for x in e["misses"])


def test_cylinder_re3900_result_paths_read_a_full_report():
    anc = menu.anchors()["cylinder-re3900-3d"]
    row = {"analysis": {"c_d_mean": 1.08, "st": 0.219, "minus_c_pb": 0.9, "l_r": 1.78}}
    assert menu.result_of(anc, {"rows": [row]}) == {"C_D": 1.08, "St": 0.219, "minus_C_pb": 0.9, "L_r": 1.78}


def test_quick_cylinder_re3900_through_the_spec():
    from fluidcraft.cases.flows import cylinder_re3900_3d

    rep = cylinder_re3900_3d.run(quick=True, spec={"re": 3900.0, "nz": [8], "span": 2.0, "t": 0.5, "conv": "quick"})
    assert rep["passed"] and rep["checks"]["finite"] and len(rep["rows"]) == 2
    assert {r["re"] for r in rep["rows"]} == {3900.0} and {r["convection"] for r in rep["rows"]} == {"quick"}
    assert {r["nz"] for r in rep["rows"]} == {8} and rep["rows"][0]["t_end"] == pytest.approx(0.5)
    got = menu.result_of(menu.anchors()["cylinder-re3900-3d"], rep)
    assert {"C_D", "minus_C_pb"} <= set(got)                    # St and L_r need a developed wake
