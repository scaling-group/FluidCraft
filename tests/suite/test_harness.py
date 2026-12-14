"""The agent harness (fluidcraft.harness): the catalogue of validated cases, ``advise`` and ``certify``, and their
subcommands of the ``fluidcraft`` entry point. Everything here runs on the CPU; the one real run is the quick
mode of B1 (Taylor-Green, a few seconds)."""

import json
import re

import pytest

from fluidcraft import cli
from fluidcraft.harness import advise, catalogue, certificate, report_checks

from _catalogue_schema import problems


@pytest.fixture(scope="module")
def entries():
    return catalogue.cases()


# ---- catalogue -------------------------------------------------------------------------------------------------

def test_catalogue_size_ids_and_schema(entries):
    assert 18 <= len(entries) <= 25
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        assert problems(e) == [], (e["id"], problems(e))


def test_catalogue_covers_the_classes_asked_for(entries):
    geos = {e["physics"]["geometry"] for e in entries}
    assert {"cylinder", "sphere", "periodic-box", "cavity", "eel", "ventricle", "micropillars"} <= geos
    assert {e["physics"]["heat"] for e in entries} >= {"none", "forced", "conjugate", "buoyancy"}
    assert {e["physics"]["body"] for e in entries} >= {"fixed", "prescribed", "free", "self-propelled", "deforming"}


def test_bench_cases_exist():
    registry = cli.discover_cases()
    for e in catalogue.cases():
        if e["bench_case"] is not None:
            assert e["bench_case"] in registry, e["id"]
            assert e["entry"] == f"fluidcraft score {e['bench_case']}"
        else:
            assert e["entry"].startswith("python -m fluidcraft.")


def test_single_source_and_swimming_speed_are_not_judged(entries):
    by = {e["id"]: e for e in entries}
    for cid in ("turek-hron-cfd-2d", "taylor-green-re1600-3d", "eel-3d", "eel-2d", "left-heart-3d", "bileaflet-valve-3d",
                "coldplate-hotspot-3d"):
        assert by[cid]["status"] == "report-only", cid
        assert not catalogue.is_judged(by[cid])
    # one good source or a comparison with a classic solver counts as validated: the airfoil is judged against our
    # OpenFOAM run in the same box
    assert by["naca0012-2d"]["status"] == "validated" and by["naca0012-2d"]["validated"][0]["judged"]
    assert by["chip-micropillars-3d"]["status"] == "showcase"
    for e in entries:
        for v in e["validated"]:
            if len(v["reference"]["sources"]) == 1 and v["reference"]["sources"][0].startswith(("Turek & Hron",
                                                                                              "Obermeier",
                                                                                              "de Tullio")):
                assert v["judged"] is False, (e["id"], v["quantity"])


def test_speed_only_for_unsteady_cases_and_worded_with_scope(entries):
    with_speed = [e for e in entries if e["speed"]]
    assert {e["id"] for e in with_speed} == {"taylor-green-re1600-3d", "eel-2d"}
    for e in with_speed:
        assert e["physics"]["steady"] is False
        assert e["speed"]["scope"]
    eel = next(e for e in entries if e["id"] == "eel-2d")["speed"]["statement"]
    assert "run by us on 12 CPU threads" in eel and "one H200" in eel and "reports" not in eel
    tgv = next(e for e in entries if e["id"] == "taylor-green-re1600-3d")["speed"]["scope"]
    assert "central" in tgv


def test_public_catalogue_wording():
    text = catalogue.PATH.read_text(encoding="utf-8")
    # entries name published sources and our own runs: no scheduler jobs or run folders, no commercial solver or
    # chip maker named as a source, no e-mail address
    for pattern in (r"\bjob\b", r"run dir", r"Fluent", r"TSMC", r"@"):
        assert not re.search(pattern, text), pattern


def test_review_corrections(entries):
    by = {e["id"]: e for e in entries}
    assert by["sphere-re100-3d"]["physics"]["steady"] and by["sphere-re100-3d"]["regime"]["Re"] == [100, 100]
    assert not by["sphere-re300-3d"]["physics"]["steady"] and by["sphere-re300-3d"]["regime"]["Re"] == [300, 300]
    cube = by["cube-natural-convection-3d"]["validated"][0]
    assert "Wakashima & Saitoh 2004" in cube["reference"]["value"] and "2.05512" in cube["ours"]
    for e in entries:
        for v in e["validated"]:
            assert not any("case module" in s for s in v["reference"]["sources"]), e["id"]
    assert "11.5 swimming periods at the same near-body spacing" in by["eel-2d"]["speed"]["scope"]
    assert "9200" not in by["eel-2d"]["speed"]["scope"]
    assert "666 s" in advise.STEADY_REDIRECT and "3169 s" in advise.STEADY_REDIRECT
    assert "GPU hours" not in advise.STEADY_REDIRECT and "16 to 32" not in advise.STEADY_REDIRECT


def test_find_by_id_bench_case_and_bare_name():
    assert catalogue.find("schaefer-turek-3d-1z")["bench_case"] == "schaefer_turek_3d_1z.run"
    assert catalogue.find("schaefer_turek_3d_1z.run")["id"] == "schaefer-turek-3d-1z"
    assert catalogue.find("schaefer_turek_3d_1z:run")["id"] == "schaefer-turek-3d-1z"
    assert catalogue.find("chip_micropillars_3d.run")["id"] == "chip-micropillars-3d"
    assert catalogue.find("no-such-case") is None


# ---- advise ----------------------------------------------------------------------------------------------------

def test_parse_description():
    s = advise.parse_description("3D cylinder in a channel at Re = 300, vortex shedding, 2% on drag")
    assert s["geometry"] == "cylinder" and s["dim"] == 3 and s["Re"] == 300 and s["body"] == "fixed"
    assert s["steady"] is False and s["target_error"] == pytest.approx(0.02)
    s = advise.parse_description("natural convection in a heated cube, Ra 1e5")
    assert s["heat"] == "buoyancy" and s["Ra"] == 1e5 and s["geometry"] == "cavity"
    s = advise.parse_description("an oscillating cylinder; time steps of the solver")
    assert s["body"] == "prescribed" and s["geometry"] == "cylinder"
    assert advise.parse_description("a fish swimming")["body"] == "self-propelled"


def test_steady_cylinder_goes_to_3d_1z_with_the_redirect():
    r = advise.advise("3D cylinder in a channel, Re 20, steady")
    assert r["matches"][0]["id"] == "schaefer-turek-3d-1z"
    assert any("body-fitted steady solver" in w for w in r["warnings"])
    g = r["matches"][0]["grid"]
    assert g["unit"] == "D/h" and g["resolution"] == 20 and abs(g["error"]) <= 0.01


def test_unsteady_problems_get_no_redirect():
    for text, first in (("3D sphere at Re 300, wake shedding", "sphere-re300-3d"),
                        ("self-propelled fish swimming in 3D", "eel-3d"),
                        ("left heart ventricle with moving walls, Re 4000", "left-heart-3d"),
                        ("water through micropillars on a chip, conjugate heat, Re 1100, unsteady", "chip-micropillars-3d"),
                        ("2D cylinder oscillating in fluid at rest, Re 100", "oscillating-cylinder-2d")):
        r = advise.advise(text)
        assert r["matches"][0]["id"] == first, (text, [m["id"] for m in r["matches"]])
        assert not any("body-fitted" in w for w in r["warnings"]), text


def test_buoyant_cavity_is_not_redirected():
    r = advise.advise({"geometry": "cavity", "dim": 3, "heat": "buoyancy", "Ra": 1e5, "steady": True})
    assert r["matches"][0]["id"] == "cube-natural-convection-3d"
    assert not any("body-fitted" in w for w in r["warnings"])


def test_out_of_scope_warnings():
    r = advise.advise("supersonic flow with shocks around a sphere, Re 5e4, wall shear stress")
    text = " ".join(r["warnings"])
    assert "different solver" in text and "above 1e4" in text and "first order at the wall" in text


def test_report_only_matches_say_so():
    r = advise.advise("self-propelled eel in 2D")
    for m in r["matches"]:
        if m["status"] in ("report-only", "showcase"):
            assert "reported, not judged" in m["judgement"]


def test_cost_scaled_from_recorded_ns_per_cell_step():
    spec = {"geometry": "micropillars", "dim": 3, "heat": "conjugate", "Re": 1128, "cells": 3.0e7, "steps": 1.0e5}
    m = advise.advise(spec)["matches"][0]
    assert m["id"] == "chip-micropillars-3d"
    est = m["cost"]["estimate"]
    # nearest recorded run in cell count: 24 rows, 1.68e7 cells, 9.1 ns per cell-step
    assert est["ns_per_cell_step"] == pytest.approx(9.1)
    assert est["wall_s"] == pytest.approx(9.1e-9 * 3.0e7 * 1.0e5)
    assert "estimate scaled from a recorded run" in est["basis"]
    heart = advise.advise({"geometry": "ventricle", "dim": 3, "body": "deforming", "cells": 4.4e7, "steps": 1e4})
    est = heart["matches"][0]["cost"]["estimate"]
    assert est["memory_gb"] == pytest.approx(88 / 22.02e6 * 4.4e7) and est["fits_one_h200"] is False


def test_hardware_quote_is_sm90_h200_only():
    r = advise.advise("3D sphere Re 300")
    assert "built for sm_90, tested on H200" in r["hardware"] and "no measurement" in r["hardware"]
    assert "Fluent" not in json.dumps(r)


def test_advise_command(capsys, tmp_path):
    assert cli.main(["advise", "3D", "sphere", "Re", "300"]) == 0
    out = capsys.readouterr().out
    assert "sphere-re100-3d" in out and "built for sm_90" in out
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"geometry": "eel", "dim": 3, "body": "self-propelled"}), encoding="utf-8")
    assert cli.main(["advise", "--spec", str(spec), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["matches"][0]["id"] == "eel-3d"


# ---- info ------------------------------------------------------------------------------------------------------

def test_info_command(capsys):
    assert cli.main(["info", "taylor-green-abc", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["case"] == "taylor_green_abc.run" and out["catalogue"]["id"] == "taylor-green-abc"
    assert "Taylor-Green" in out["docstrings"]["module_doc"]
    assert cli.main(["info", "taylor_couette_2d_wall_shift.wall_shift", "--json"]) == 0        # a case outside the catalogue
    out = json.loads(capsys.readouterr().out)
    assert out["catalogue"] is None and out["note"]
    assert cli.main(["info", "settling-sphere-3d"]) == 0            # in the catalogue, no case of this entry point
    assert "python -m fluidcraft.cases.bodies.settling_sphere_3d" in capsys.readouterr().out


# ---- certify ---------------------------------------------------------------------------------------------------

def test_lookup_paths():
    r = {"a": {"b": [1, 2, 3]}, "rows": [{"x": 1.0}, {"x": 2.0}, {"y": 0}]}
    assert report_checks.lookup(r, "a.b[-1]") == [3]
    assert report_checks.lookup(r, "rows[*].x") == [1.0, 2.0]
    assert report_checks.lookup(r, "a.c") == []


def _stub(**checks):
    return {"case": "STUB", "checks": {"ran": True, **checks}, "passed": all(checks.values())}


def test_certificate_of_a_stub_report():
    entry = catalogue.find("chip-micropillars-3d")
    good = _stub(results_finite=True, momentum_conserved=True)
    good["runs"] = [{"final": {"out_bulk_rise": 3.0217, "out_balance_rise": 3.0210}}]
    c = report_checks.certificate(good, "chip_micropillars_3d.run", True, entry)
    by = {k["name"]: k for k in c["checks"]}
    assert c["verdict"] == "pass"
    assert by["conservation"]["value"] == pytest.approx(3.0217 / 3.0210 - 1) and by["conservation"]["threshold"] == 0.005
    assert by["quick_reference"]["verdict"] == "n/a"
    leak = _stub(results_finite=True)
    leak["runs"] = [{"final": {"out_bulk_rise": 3.1, "out_balance_rise": 3.0}}]
    assert report_checks.certificate(leak, "chip_micropillars_3d.run", True, entry)["verdict"] == "fail"
    short = _stub(results_finite=True)
    short["runs"] = [{"resume": True}]
    c = report_checks.certificate(short, "chip_micropillars_3d.run", True, entry)
    assert c["verdict"] == "pass" and {k["name"]: k for k in c["checks"]}["conservation"]["verdict"] == "n/a"
    nan = _stub(results_finite=False)
    assert report_checks.certificate(nan, "X", True, None)["verdict"] == "fail"
    own = _stub(results_finite=True, divergence=False)
    c = report_checks.certificate(own, "X", True, None)
    assert c["verdict"] == "fail" and "divergence" in {k["name"]: k for k in c["checks"]}["case_checks"]["note"]


def test_a_report_with_nothing_to_read_does_not_pass():
    c = report_checks.certificate({"case": "X", "note": "text only", "checks": {"ran": True, "finiteness_observed": False}},
                            "x.X", True, None)
    fin = {k["name"]: k for k in c["checks"]}["finite"]
    assert c["verdict"] == "fail" and fin["verdict"] == "fail" and "nothing numeric" in fin["note"]
    assert c["says"] == report_checks.SAYS["fail"] and "healthy" not in c["says"]


def _device_quick_report(**run):
    """A quick report of a device case as fluidcraft.cases.common.quick_run.verdict leaves it: no JAX state was seen."""
    return {"case": "coldplate_hotspot_3d.run", "quick": True, "runs": [{"nc": 8, "resume": True, "flow_throughs": 0.4,
                                                    "records": [{"t": 1.0, "dp_pa": 700.0, "fastest": {"speed": 1.3}}],
                                                    **run}],
            "checks": {"ran": True, "finiteness_observed": False}, "passed": False, "full_size_passed": True}


def test_no_observed_state_finite_report_passes_from_the_report():
    c = report_checks.certificate(_device_quick_report(), "coldplate_hotspot_3d.run", True, catalogue.find("coldplate_hotspot_3d.run"))
    fin = {k["name"]: k for k in c["checks"]}["finite"]
    assert fin["verdict"] == "pass" and fin["value"]["source"].startswith("the report's numbers")
    assert fin["value"]["numbers"] >= 4 and fin["value"]["not_finite"] == []
    assert c["verdict"] == "pass" and c["says"] == report_checks.SAYS["pass"]


def test_no_observed_state_nan_in_report_fails_with_its_path():
    rep = _device_quick_report()
    rep["runs"][0]["records"][0]["dp_pa"] = float("nan")
    c = report_checks.certificate(rep, "coldplate_hotspot_3d.run", True, catalogue.find("coldplate_hotspot_3d.run"))
    fin = {k["name"]: k for k in c["checks"]}["finite"]
    assert fin["verdict"] == "fail" and fin["value"]["not_finite"] == ["runs[0].records[0].dp_pa"]
    assert c["verdict"] == "fail" and "healthy" not in c["says"]
    # an infinite number and a false finite flag of the case are failures too; the same through a stored JSON report
    rep = _device_quick_report(finite=False)
    assert report_checks.certificate(rep, "coldplate_hotspot_3d.run", True, None)["verdict"] == "fail"
    rep = json.loads(json.dumps(_device_quick_report(dp=float("inf"))))
    assert report_checks.certificate(rep, "coldplate_hotspot_3d.run", True, None)["verdict"] == "fail"


def test_an_error_written_by_the_case_fails():
    rep = _device_quick_report(error="RuntimeError: CUDA error: out of memory")
    c = report_checks.certificate(rep, "coldplate_hotspot_3d.run", True, None)
    assert c["verdict"] == "fail" and {k["name"]: k for k in c["checks"]}["errors"]["verdict"] == "fail"


def test_h11_quick_report_checks_injected_heat_and_says_why_the_balance_is_absent():
    entry = catalogue.find("chip_micropillars_3d.run")
    rep = {"case": "chip_micropillars_3d.run", "runs": [{"n": 1, "rows": 12, "resume": True, "flow_throughs": 0.6,
                                    "injected": {"total_w": 8.45664, "exact_w": 8.45664, "rel": 1.3e-14}}],
           "checks": {"ran": True, "finiteness_observed": False}, "passed": False}
    c = report_checks.certificate(rep, "chip_micropillars_3d.run", True, entry)
    by = {k["name"]: k for k in c["checks"]}
    assert by["injected_heat"]["verdict"] == "pass" and by["injected_heat"]["threshold"] == 1e-12
    assert by["conservation"]["verdict"] == "n/a" and "spin-up" in by["conservation"]["note"]
    assert c["verdict"] == "pass"
    rep["runs"][0]["injected"]["rel"] = 3e-9
    assert report_checks.certificate(rep, "chip_micropillars_3d.run", True, entry)["verdict"] == "fail"


def test_missing_cuda_layer_is_unavailable_not_failed():
    rep = {"case": "chip_micropillars_3d.run", "runs": [{"n": 1, "error": "RuntimeError: the CUDA extension _fluidcraft_step3d is not "
                                                     "built (cmake -S cuda -B build)"}],
           "checks": {"ran": True, "finiteness_observed": False}, "passed": False}
    c = report_checks.certificate(rep, "chip_micropillars_3d.run", True, catalogue.find("chip_micropillars_3d.run"))
    assert c["verdict"] == "unavailable" and c["checks"][0]["name"] == "device"
    assert certificate.EXIT[c["verdict"]] == 3
    # a failed check that saw a number wins over a missing device elsewhere in the report
    rep2 = {"case": "chip_micropillars_3d.run", "runs": [{"n": 1, "error": "RuntimeError: the CUDA extension _fluidcraft_step3d is not built"},
                                    {"n": 2, "done": True}],
            "checks": {"ran": True, "results_finite": False}, "passed": False}
    assert report_checks.certificate(rep2, "chip_micropillars_3d.run", True, catalogue.find("chip_micropillars_3d.run"))["verdict"] == "fail"


def test_run_case_turns_a_crash_into_a_failed_certificate():
    def raiser(message, kind=RuntimeError):
        def run(quick=False):
            raise kind(message)
        return run

    assert report_checks.run_case(raiser("bad grid", ValueError), "x.BOOM", True, None)["verdict"] == "fail"
    assert report_checks.run_case(raiser("the CUDA extension _fluidcraft_step3d is not built (cmake -S cuda -B build)"),
                            "x.DEV", True, None)["verdict"] == "unavailable"
    assert report_checks.run_case(raiser("no CUDA device"), "x.DEV", True, None)["verdict"] == "unavailable"
    # CUDA runtime errors and import errors are failures of the run, not a missing device
    for message, kind in (("CUDA error: out of memory", RuntimeError),
                          ("CUDA error: an illegal memory access was encountered", RuntimeError),
                          ("cudaErrorLaunchFailure on sm_90", RuntimeError),
                          ("No module named 'scipy'", ImportError)):
        c = report_checks.run_case(raiser(message, kind), "x.ERR", True, None)
        assert c["verdict"] == "fail" and certificate.EXIT[c["verdict"]] == 1, message


def test_run_case_records_the_convection_scheme():
    def ok(quick=False):
        return {"case": "OK", "checks": {"finite": True}, "passed": True}

    c = report_checks.run_case(ok, "x.OK", True, None)
    assert c["verdict"] == "pass" and c["convection_default"] in ("quick", "central")


def test_certify_b1_quick_on_the_cpu(capsys, tmp_path):
    out = tmp_path / "cert.json"
    assert cli.main(["certify", "taylor-green-abc", "--quick", "--out", str(out)]) == 0
    c = json.loads(out.read_text(encoding="utf-8"))
    by = {k["name"]: k for k in c["checks"]}
    assert c["verdict"] == "pass" and c["case"] == "taylor_green_abc.run" and c["mode"] == "quick"
    for name in ("2d_spatial_order_l2_u", "3d_spatial_order_l2_u"):
        v = by["quick_reference:" + name]
        assert v["verdict"] == "pass" and 1.9 <= v["value"] <= 2.1
    assert by["finite"]["verdict"] == "pass"
    capsys.readouterr()


def test_certify_a_stored_report_and_an_entry_without_a_case(capsys, tmp_path):
    rep = tmp_path / "b1.json"
    rep.write_text(json.dumps({"case": "taylor_green_abc.run", "quick": True, "checks": {"ran": True, "results_finite": True},
                               "passed": True, "spatial_2d": {"orders": {"l2_u": [1.99, 2.35]}}}), encoding="utf-8")
    assert cli.main(["certify", "taylor_green_abc.run", "--report", str(rep)]) == 1     # 2.35 is outside [1.9, 2.1]
    c = json.loads(capsys.readouterr().out)
    assert {k["name"]: k for k in c["checks"]}["quick_reference:2d_spatial_order_l2_u"]["verdict"] == "fail"
    assert c["source"] == "b1.json"
    assert cli.main(["certify", "settling-sphere-3d", "--quick"]) == 3
    c = json.loads(capsys.readouterr().out)
    assert c["verdict"] == "unavailable" and "--report" in c["checks"][0]["note"]
    assert c["says"] == "no runnable case here; use --report" and "CUDA" not in c["says"]
