"""The level-1 spec checks of the harness: knobs (``KNOBS`` beside ``CASES``), ``case.toml`` (``CaseSpec``), certificate version 2 and
``fluidcraft score|certify --spec``. Everything runs on the CPU; the cases' solvers are replaced by recorders where
a test only needs to see which values reach them, and the one real run is the quick mode of taylor_green_abc.run."""

import json
import math
import os

import pytest

from fluidcraft.cases.flows import schaefer_turek_2d, turek_hron_cfd_2d, taylor_green_abc
from fluidcraft.cases.bodies import oscillating_cylinder_2d, eel_2d, eel_3d
from fluidcraft.cases.heat import (
    cube_natural_convection_3d,
    coldplate_hotspot_3d,
    chip_micropillars_3d,
)
from fluidcraft import cli
from fluidcraft.harness import advise, catalogue, certificate, certify, envelope, knobs, spec
from fluidcraft.harness.knobs import Knob

FIVE = {"taylor_green_abc.run": (taylor_green_abc, "run"),
        "oscillating_cylinder_2d.run": (oscillating_cylinder_2d, "run"),
        "schaefer_turek_2d.run": (schaefer_turek_2d, "run"),
        "chip_micropillars_3d.run": (chip_micropillars_3d, "run"),
        "eel_3d.run": (eel_3d, "run"),
        "turek_hron_cfd_2d.run": (turek_hron_cfd_2d, "run"),
        "cube_natural_convection_3d.run": (cube_natural_convection_3d, "run"),
        "coldplate_hotspot_3d.run": (coldplate_hotspot_3d, "run"),
        "eel_2d.run": (eel_2d, "run")}


@pytest.fixture(autouse=True)
def _no_fluidcraft_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("FLUIDCRAFT_"):
            monkeypatch.delenv(name)


# ---- knobs -----------------------------------------------------------------------------------------------------

K = [Knob("case", "str", default="a", choices=("a", "b"), env="FLUIDCRAFT_T_CASE", recorded=("a",),
          regime={"a": {"Re": 100}, "b": {"Re": 35}}),
     Knob("n", "ints", default=(16, 32), quick=(8,), env="FLUIDCRAFT_T_N", env_in_quick=False, role="resolution",
          recorded_range=(16, 64)),
     Knob("shift", "bool", default=False, recorded=(True,), role="numerics"),
     Knob("dir", "str", default=".", env="FLUIDCRAFT_T_DIR", role="io")]


def test_resolution_order_spec_env_default():
    r = knobs.resolve(K, None, False, {})
    assert r.values == {"case": "a", "n": (16, 32), "shift": False, "dir": "."} and not r.problems
    assert set(r.sources.values()) == {"default"}
    r = knobs.resolve(K, None, True, {"FLUIDCRAFT_T_CASE": "b", "FLUIDCRAFT_T_N": "64 128"})
    assert r.values["case"] == "b" and r.sources["case"] == "env FLUIDCRAFT_T_CASE"
    assert r.values["n"] == (8,) and "FLUIDCRAFT_T_N" in r.env_ignored        # not read in quick runs
    r = knobs.resolve(K, None, False, {"FLUIDCRAFT_T_N": "64+128"})
    assert r.values["n"] == (64, 128)
    r = knobs.resolve(K, {"case": "b", "n": [32], "shift": True}, False, {})
    assert r.values == {"case": "b", "n": (32,), "shift": True, "dir": "."} and r.sources["n"] == "spec"


def test_resolution_problems():
    r = knobs.resolve(K, {"case": "c", "nn": 1, "shift": 1}, False, {"FLUIDCRAFT_T_N": "x"})
    text = " | ".join(r.problems)
    assert "'c' is not one of" in text and "unknown knob 'nn'" in text and "expected true or false" in text
    assert "FLUIDCRAFT_T_N='x'" in text
    r = knobs.resolve(K, {"case": "b"}, False, {"FLUIDCRAFT_T_CASE": "a"})
    assert any("set it in one place" in p for p in r.problems)
    assert not knobs.resolve(K, {"case": "a"}, False, {"FLUIDCRAFT_T_CASE": "a"}).problems
    with pytest.raises(ValueError, match="unknown knob"):
        knobs.values(K, {"nope": 1})
    with pytest.raises(ValueError):
        Knob("geometry")                       # reserved
    with pytest.raises(ValueError):
        Knob("x", env="OTHER_X")


def test_env_only_knobs_cannot_be_set_by_a_spec():
    r = knobs.resolve(eel_2d.KNOBS["run"], {"ckpt": "/x"}, False, {"FLUIDCRAFT_EEL_2D_CKPT": "/y"})
    assert any("read from FLUIDCRAFT_EEL_2D_CKPT only" in p for p in r.problems) and r.values["ckpt"] == "/y"
    # regime numbers and the grid measure come out of composite run strings
    vals = knobs.values(cube_natural_convection_3d.KNOBS["run"], {"runs": ["1e5:60", "1e6:124"]})
    assert knobs.regime_of(cube_natural_convection_3d.KNOBS["run"], vals) == {"Ra": [1e5, 1e6]}
    assert cube_natural_convection_3d.KNOBS["run"][0].resolution_of(vals["runs"]) == [60, 124]
    assert eel_2d.KNOBS["run"][0].resolution_of(("0.02:1",)) == [100.0]


def test_undeclared_environment_variables():
    env = {"FLUIDCRAFT_T_CASE": "a", "FLUIDCRAFT_SECRET": "1", "FLUIDCRAFT_FIELDS_DIR": "/x",
           "FLUIDCRAFT_WITH_POISSON3D": "ON", "PATH": "/bin"}
    assert knobs.undeclared_env(K, env) == ["FLUIDCRAFT_SECRET"]
    assert knobs.undeclared_env(None, env) == ["FLUIDCRAFT_SECRET", "FLUIDCRAFT_T_CASE"]


def test_parameter_hash_covers_the_variant_not_the_output_folder():
    a = knobs.parameters_sha256("t.T", K, knobs.values(K, None, False, {}))
    b = knobs.parameters_sha256("t.T", K, knobs.values(K, {"dir": "/elsewhere"}, False, {}))
    c = knobs.parameters_sha256("t.T", K, knobs.values(K, {"case": "b"}, False, {}))
    d = knobs.parameters_sha256("u.U", K, knobs.values(K, None, False, {}))
    assert a == b and a != c and a != d
    assert knobs.regime_of(K, {"case": "b"}) == {"Re": 35}


# ---- case.toml -------------------------------------------------------------------------------------------------

def _toml(tmp_path, text, name="case.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_case_toml_parses_and_resolves(tmp_path):
    p = _toml(tmp_path, '[case]\nanchor = "oscillating-cylinder-2d"\nlevel = 1\n[knobs]\ncase = "re35kc1"\n'
                        'd = [16]\n[geometry]\nprogram = "geometry.py"\nparams = { radius = 0.6 }\n[run]\nquick = true\n')
    cs = spec.load(p)
    assert cs.bench == "oscillating_cylinder_2d.run" and cs.level == 1 and cs.quick is True and cs.core == "projection"
    assert cs.geometry["program"].endswith("geometry.py") and os.path.isabs(cs.geometry["program"])
    assert len(cs.sha256) == 64
    res = spec.validate(cs, oscillating_cylinder_2d.KNOBS["run"], quick=True, environ={})
    assert not res.problems and res.values["case"] == "re35kc1" and res.values["d"] == (16,)
    assert res.extra["geometry"]["params"] == {"radius": 0.6}


@pytest.mark.parametrize("text, words", [
    ('[case]\nanchor = "no-such"\n', "not in the catalogue"),
    ('[case]\nanchor = "oscillating_cylinder_2d.run"\n', "must be a catalogue id"),
    ('[case]\nanchor = "oscillating-cylinder-2d"\nbench = "schaefer_turek_2d.run"\n', "not the anchor's bench case"),
    ('[case]\nanchor = "oscillating-cylinder-2d"\nfoo = 1\n[extra]\n', "unknown section [extra]"),
    ('[case]\nanchor = "oscillating-cylinder-2d"\nlevel = 7\n', "level must be one of"),
    ('[case]\nanchor = "settling-sphere-3d"\n', "has no bench case"),
    ('[case]\nanchor = "oscillating-cylinder-2d"\n[knobs]\ngeometry = 1\n', "not a knob"),
    ('[case\n', "not valid TOML"),
])
def test_case_toml_errors(tmp_path, text, words):
    with pytest.raises(spec.SpecError) as ex:
        spec.load(_toml(tmp_path, text))
    assert words in str(ex.value)


def test_unknown_knob_in_case_toml_is_a_problem(tmp_path):
    cs = spec.load(_toml(tmp_path, '[case]\nanchor = "oscillating-cylinder-2d"\n[knobs]\nRe = 35\n'))
    assert any("unknown knob 'Re'" in p for p in spec.validate(cs, oscillating_cylinder_2d.KNOBS["run"], False, {}).problems)


# ---- the five cases: declarations, and spec=None against the resolved defaults ------------------------------------

@pytest.mark.parametrize("key", sorted(FIVE))
def test_knobs_declared_beside_cases(key):
    module, name = FIVE[key]
    declared = module.KNOBS[name]
    assert cli._declared(module.CASES[name]) is declared
    assert all(isinstance(k, Knob) for k in declared)
    assert sum(k.role == "resolution" for k in declared) == 1
    for quick in (False, True):
        assert knobs.resolve(declared, None, quick, {}).problems == []
    json.dumps(knobs.describe(declared))


def _same_calls(monkeypatch, module, target, run, quick, environ=None):
    """The arguments ``run`` hands to ``module.target`` with spec=None and with the resolved values."""
    calls = []

    def record(*args, **kw):
        kw.pop("deadline", None)          # wall-clock time
        calls.append((args, kw))
        raise _Stop

    for k, v in (environ or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(module, target, record)
    declared = knobs.declaration(module, [n for n, f in module.CASES.items() if f is run][0])
    full = knobs.resolve(declared, None, quick).as_spec()
    for s in (None, full):
        with pytest.raises(_Stop):
            run(quick=quick, spec=s)
    assert len(calls) == 2 and calls[0] == calls[1], calls
    return calls[0]


class _Stop(BaseException):
    pass


@pytest.mark.parametrize("quick", [False, True])
def test_b3_default_path_unchanged(monkeypatch, quick):
    args, kw = _same_calls(monkeypatch, oscillating_cylinder_2d, "simulate", oscillating_cylinder_2d.run, quick)
    assert args == ("re100kc5", 16)
    assert kw["domain"] == (7.75 if quick else oscillating_cylinder_2d.DOMAIN) and kw["periods"] == (1 if quick else None)
    assert kw["wall_shift"] is False and kw["conv"] is None and kw["tol"] == 1e-10
    args, _ = _same_calls(monkeypatch, oscillating_cylinder_2d, "simulate", oscillating_cylinder_2d.run, quick, {"FLUIDCRAFT_OSCILLATING_CYLINDER_CASE": "re35kc1"})
    assert args[0] == "re35kc1"


@pytest.mark.parametrize("quick", [False, True])
def test_b2_h11_swv_b1_default_paths_unchanged(monkeypatch, quick):
    args, _ = _same_calls(monkeypatch, schaefer_turek_2d, "_row", schaefer_turek_2d.run, quick, {"FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS": "1 2"})
    assert args[0] == (-1 if quick else 1)
    args, kw = _same_calls(monkeypatch, chip_micropillars_3d, "run", chip_micropillars_3d.run_h11, quick,
                           {"FLUIDCRAFT_MICROPILLARS_ROWS": "24", "FLUIDCRAFT_MICROPILLARS_DIR": str(os.getcwd())})
    assert args[:4] == (1, 24, 3.6, 300.0 if quick else 6000.0) and kw["tag"] is None
    calls = []
    monkeypatch.setattr(chip_micropillars_3d, "run", lambda *a, **kw: calls.append(kw) or {"n": 1, "done": True})
    chip_micropillars_3d.run_h11(quick, spec=knobs.resolve(chip_micropillars_3d.KNOBS["run"], {"lpm": 4.0}, quick).as_spec())
    chip_micropillars_3d.run_h11(quick)
    assert calls[0]["tag"] == "h11_n1_r24_lpm4" and calls[1]["tag"] is None
    args, kw = _same_calls(monkeypatch, eel_3d, "swim", eel_3d.run_swims, quick)
    assert args[0]["res"] == (32 if quick else 128) and args[0]["gait"] == "carling"
    args, _ = _same_calls(monkeypatch, turek_hron_cfd_2d, "_row", turek_hron_cfd_2d.run, quick, {"FLUIDCRAFT_TUREK_HRON_LEVELS": "0 1"})
    assert args[0] == (-1 if quick else 0)
    args, kw = _same_calls(monkeypatch, coldplate_hotspot_3d, "run", coldplate_hotspot_3d.run_h5, quick, {"FLUIDCRAFT_COLDPLATE_RE": "400",
                                                                       "FLUIDCRAFT_COLDPLATE_DIR": str(os.getcwd())})
    assert args[:3] == (8, 400.0, 300.0 if quick else 7200.0) and kw["init"] is None
    args, kw = _same_calls(monkeypatch, cube_natural_convection_3d, "run_cube", cube_natural_convection_3d.run_h2, quick, {"FLUIDCRAFT_CUBE_RUNS": "1e5:60",
                                                                              "FLUIDCRAFT_CUBE_DIR": str(os.getcwd())})
    assert args[:2] == (1e5, 60) and kw["t_max"] == (40.0 if quick else 400.0)
    args, kw = _same_calls(monkeypatch, eel_2d, "swim", eel_2d.run_swims, quick)
    assert args[:2] == ((0.04, 1) if quick else (0.02, 0))
    args, kw = _same_calls(monkeypatch, taylor_green_abc, "spatial_convergence", taylor_green_abc.b1, quick)
    assert args[1] == ((16, 32, 64) if quick else (16, 32, 64, 128, 256)) and kw["convection"] == "central"


# ---- certificate version 2 -------------------------------------------------------------------------------------

def _rows(*extra, skip=()):
    return [certificate.check(n, True, None, "pass") for n in certificate.REQUIRED if n not in skip] + list(extra)


def _assemble(rows, **kw):
    return certificate.assemble(level=0, subject={}, anchor=None, trust=None, provenance={}, hardware={}, run={},
                                checks=rows, **kw)


def test_verdicts():
    assert _assemble(_rows())["verdict"] == "pass"
    assert _assemble(_rows(skip=("finite",)))["verdict"] == "incomplete"
    na = certificate.check("finite", None, None, "n/a")
    c = _assemble(_rows(na, skip=("finite",)))
    assert c["verdict"] == "incomplete" and c["summary"]["required_missing"] == ["finite"]
    assert "missing: finite" in c["says"]
    many_na = [certificate.check(f"m{i}", None, 1, "n/a", evidence="E3") for i in range(3)]
    assert _assemble(_rows(*many_na))["verdict"] == "incomplete"                     # mostly n/a: no pass
    own_ok = certificate.check("case_checks", {"x": True}, None, "pass", evidence="E0", source="case")
    own_bad = certificate.check("case_checks", {"x": False}, None, "fail", evidence="E0", source="case")
    assert own_ok["counts"] is False
    assert _assemble(_rows(own_ok, skip=("finite",)))["verdict"] == "incomplete"     # self-report adds no trust
    assert _assemble(_rows(own_bad))["verdict"] == "fail"                            # but a self-reported failure fails
    assert _assemble(_rows(certificate.check("x", 1, 0, "fail")), unavailable=True)["verdict"] == "fail"
    assert _assemble(_rows(skip=("finite",)), unavailable=True)["verdict"] == "unavailable"
    assert certificate.EXIT["incomplete"] == 4


def test_id_verify_and_read_both_versions():
    c = _assemble(_rows())
    assert certificate.verify(c) and certificate.read(c)["schema"] == 2 and certificate.read(c)["id_ok"]
    edited = json.loads(json.dumps(c))
    edited["subject"] = {"spec": {"case": "re100kc5"}}
    assert not certificate.verify(edited) and certificate.read(edited)["verdict"] == "fail"
    v1 = {"certificate": "fluidcraft-certificate/1", "verdict": "pass", "checks": [{"name": "ran"}]}
    r = certificate.read(v1)
    assert r["schema"] == 1 and r["verdict"] == "pass" and "version 1 rules" in r["note"]
    with pytest.raises(ValueError):
        certificate.read({"case": "taylor_green_abc.run"})


def _b3_stub_report(case):
    return {"case": "oscillating_cylinder_2d.run", "quick": True, "results": [{"c_d": 5.0, "finite": True, "setup": {"case": case}}],
            "checks": {"ran": True, "final_states_finite": True, "finite": True}, "passed": True,
            "convection_default": "quick"}


def test_j11_the_variant_is_recorded(monkeypatch):
    """FLUIDCRAFT_OSCILLATING_CYLINDER_CASE=re35kc1: the certificate records the variant, not the anchor's (100, 5)."""
    seen = []

    def fake_run(quick=False, spec=None):
        seen.append(spec)
        return _b3_stub_report(spec["case"])

    monkeypatch.setitem(oscillating_cylinder_2d.CASES, "run", fake_run)
    monkeypatch.setenv("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE", "re35kc1")
    entry = catalogue.find("oscillating-cylinder-2d")
    c = certify.run_case(fake_run, "oscillating_cylinder_2d.run", True, entry, oscillating_cylinder_2d.KNOBS["run"])
    assert seen[0]["case"] == "re35kc1" and seen[0]["d"] == (16,)
    s = c["subject"]
    assert s["spec"]["case"] == "re35kc1" and s["spec_source"]["knobs"]["case"] == "env FLUIDCRAFT_OSCILLATING_CYLINDER_CASE"
    assert s["regime"] == {"Re": 35.0, "KC": 1.0} and c["level"] == 1
    assert c["anchor"]["catalogue_id"] == "oscillating-cylinder-2d" and "not of this run" in c["anchor"]["note"]
    assert c["trust"]["envelope"] == "outside" and "validated" not in c["says"].replace("not validated", "")
    assert c["verdict"] == "pass" and certificate.verify(c)
    monkeypatch.delenv("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE")
    d = certify.run_case(fake_run, "oscillating_cylinder_2d.run", True, entry, oscillating_cylinder_2d.KNOBS["run"])
    assert d["subject"]["spec"]["case"] == "re100kc5" and d["subject"]["spec_sha256"] != s["spec_sha256"]


def test_undeclared_variable_fails_without_running(monkeypatch):
    def never(quick=False, spec=None):
        raise AssertionError("ran")

    monkeypatch.setenv("FLUIDCRAFT_OSCILLATING_CYLINDER_SECRET_KNOB", "1")
    c = certify.run_case(never, "oscillating_cylinder_2d.run", True, catalogue.find("oscillating_cylinder_2d.run"), oscillating_cylinder_2d.KNOBS["run"])
    by = {x["name"]: x for x in c["checks"]}
    assert c["verdict"] == "fail" and by["env.declared"]["value"] == ["FLUIDCRAFT_OSCILLATING_CYLINDER_SECRET_KNOB"]
    assert by["ran"]["verdict"] == "n/a" and "not run" in by["ran"]["note"]


def test_second_reader_findings(tmp_path, capsys, monkeypatch):
    # two knobs giving the same regime number are measured against their own recorded values
    entry = catalogue.find("taylor-green-abc")
    env = envelope.of_entry(entry, taylor_green_abc.KNOBS["run"])
    res = knobs.resolve(taylor_green_abc.KNOBS["run"], {"nu_2d": 0.1}, False, {})
    ops = certify._operators(taylor_green_abc.KNOBS["run"], res.values, None)
    t = envelope.trust(entry, env, certify._variant(taylor_green_abc.KNOBS["run"], res, "projection", ops, None))
    assert t["envelope"] == "outside" and t["distance"]["regime"]["Re (nu_2d)"] == pytest.approx(1.0)
    # a resolution that cannot be read is not inside
    d = envelope.distance({"regime": {}, "knobs": {}, "operators": {}, "resolution": {"knob": "runs",
                           "recorded": [64, 256], "min_judged": 64}}, {"resolution": None})
    assert envelope.classify(d)[0] == "outside"
    # a TOML string for a list-of-strings knob splits at spaces
    assert knobs.values(eel_2d.KNOBS["run"], {"runs": "0.02:0 0.02:1"})["runs"] == ("0.02:0", "0.02:1")
    # a stored quick report keeps its mode, its env-only knobs and the environment of its run
    rep = {"case": "eel_2d.run", "rows": [{"speed": 0.5, "finite": True}], "quick_rule": "...",
           "checks": {"ran": True, "results_finite": True}, "passed": True,
           "knobs": {"values": {"runs": ["0.04:1:0.5"], "budget": 1e9, "ckpt": "/x", "resume": None}, "quick": True,
                     "fluidcraft_env": {"FLUIDCRAFT_EEL_2D_CKPT": "/x", "FLUIDCRAFT_OTHER": "1"}}}
    c = certify.from_report(rep, "eel_2d.run", False, catalogue.find("eel-2d"), eel_2d.KNOBS["run"], source="r.json")
    by = {x["name"]: x for x in c["checks"]}
    assert c["mode"] == "quick" and c["subject"]["spec"]["ckpt"] == "/x" and by["spec.schema"]["verdict"] == "pass"
    assert by["env.declared"]["value"] == ["FLUIDCRAFT_OTHER"] and c["verdict"] == "fail"
    # a report of a case without knobs and without the run's environment cannot pass
    c = certify.from_report({"case": "X", "checks": {"ran": True, "results_finite": True}, "x": 1.0, "passed": True},
                             "x.X", True, None, None, source="r.json")
    assert {x["name"]: x for x in c["checks"]}["env.declared"]["verdict"] == "n/a" and c["verdict"] == "incomplete"


def test_case_checks_are_e0_and_finite_is_read_by_the_judge():
    entry = catalogue.find("oscillating-cylinder-2d")
    res = knobs.resolve(oscillating_cylinder_2d.KNOBS["run"], None, False, {})
    rep = {"case": "oscillating_cylinder_2d.run", "results": [{"c_d": float("nan")}], "checks": {"finite": True, "converged": True},
           "passed": True}
    c = certify.build(rep, "oscillating_cylinder_2d.run", False, entry, oscillating_cylinder_2d.KNOBS["run"], res)
    by = {x["name"]: x for x in c["checks"]}
    assert by["case_checks"]["evidence"] == "E0" and by["case_checks"]["counts"] is False
    assert by["finite"]["verdict"] == "fail" and "judge" in by["finite"]["note"]   # the case said finite; it is not
    assert c["verdict"] == "fail"


def test_envelope_classes():
    entry = catalogue.find("oscillating-cylinder-2d")
    env = envelope.of_entry(entry, oscillating_cylinder_2d.KNOBS["run"])
    assert env["regime"] == {"Re": [100.0, 100.0], "KC": [5.0, 5.0]} and env["operators"]["convection"] == ["central"]

    def cls(sp, quick=False, conv="central"):
        res = knobs.resolve(oscillating_cylinder_2d.KNOBS["run"], sp, quick, {})
        ops = certify._operators(oscillating_cylinder_2d.KNOBS["run"], res.values, {"convection_default": conv})
        return envelope.trust(entry, env, certify._variant(oscillating_cylinder_2d.KNOBS["run"], res, "projection", ops, None))

    assert cls({"shift": True, "conv": "central", "d": [64, 128]})["envelope"] == "inside"
    # a quick run inside the envelope is recorded as inside but gives no E4 evidence
    res = knobs.resolve(chip_micropillars_3d.KNOBS["run"], None, True, {})
    rep = {"case": "chip_micropillars_3d.run", "runs": [{"n": 1, "resume": True, "injected": {"rel": 1e-14}}], "convection_default": "quick",
           "checks": {"ran": True, "results_finite": True}, "passed": True}
    c = certify.build(rep, "chip_micropillars_3d.run", True, catalogue.find("chip_micropillars_3d.run"), chip_micropillars_3d.KNOBS["run"], res)
    by = {x["name"]: x for x in c["checks"]}
    assert c["trust"]["envelope"] == "inside" and by["envelope"]["verdict"] == "n/a" and "E4" not in c["trust"]["evidence"]
    assert c["trust"]["claim"].startswith("a quick run")
    full = certify.build(dict(rep, quick=False), "chip_micropillars_3d.run", False, catalogue.find("chip_micropillars_3d.run"), chip_micropillars_3d.KNOBS["run"],
                          knobs.resolve(chip_micropillars_3d.KNOBS["run"], None, False, {}))
    assert {x["name"]: x for x in full["checks"]}["envelope"]["verdict"] == "pass" and "E4" in full["trust"]["evidence"]
    quick = cls(None, quick=True, conv="quick")
    assert quick["envelope"] == "outside" and any("convection quick" in r for r in quick["reasons"])
    t = cls({"case": "re35kc1", "shift": True, "conv": "central", "d": [128]})
    assert t["envelope"] == "outside" and t["distance"]["regime"]["KC"] == pytest.approx(0.699, abs=1e-3)
    base = {"regime": {"Re": [100, 100]}, "knobs": {}, "operators": {}, "resolution": None}
    assert envelope.classify(envelope.distance(base, {"regime": {"Re": 150}}))[0] == "adjacent"   # 0.18 decades
    assert envelope.classify(envelope.distance(base, {"regime": {"Re": 250}}))[0] == "outside"    # 0.40 decades
    geo = envelope.distance(base, {"geometry": {"relative_change": {"radius": 0.08}}})
    assert envelope.classify(geo)[0] == "adjacent"
    assert envelope.classify(envelope.distance(base, {"regime": {"Ra": 1e5}}))[0] == "outside"     # no Ra on record


# ---- command line ----------------------------------------------------------------------------------------------

def test_certify_b1_with_spec_on_the_cpu(capsys, tmp_path):
    p = _toml(tmp_path, '[case]\nanchor = "taylor-green-abc"\n[knobs]\ngrids_2d = [16, 32, 64]\n[run]\nquick = true\n')
    out = tmp_path / "cert.json"
    assert cli.main(["certify", "--spec", str(p), "--out", str(out)]) == 0
    c = json.loads(out.read_text(encoding="utf-8"))
    assert c["certificate"] == "fluidcraft-certificate/2" and c["verdict"] == "pass" and c["mode"] == "quick"
    assert c["subject"]["spec"]["grids_2d"] == [16, 32, 64] and c["subject"]["spec_source"]["knobs"]["grids_2d"] == "spec"
    assert c["subject"]["spec_source"]["case_toml_sha256"] and certificate.verify(c)
    by = {k["name"]: k for k in c["checks"]}
    assert by["quick_reference:2d_spatial_order_l2_u"]["evidence"] == "E3"
    assert by["spec.schema"]["verdict"] == "pass" and by["env.declared"]["verdict"] == "pass"
    assert c["provenance"]["commit"] is None or len(c["provenance"]["commit"]) == 40
    # the stored certificate is read back and checked
    capsys.readouterr()
    assert cli.main(["certify", "taylor_green_abc.run", "--report", str(out)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["schema"] == 2 and got["id_ok"] is True and got["verdict"] == "pass"
    edited = json.loads(out.read_text(encoding="utf-8"))
    edited["subject"]["spec"]["grids_2d"] = [16, 32, 64, 128]
    out.write_text(json.dumps(edited), encoding="utf-8")
    assert cli.main(["certify", "taylor_green_abc.run", "--report", str(out)]) == 1
    assert json.loads(capsys.readouterr().out)["id_ok"] is False


def test_certify_spec_errors_and_undeclared_env(capsys, tmp_path, monkeypatch):
    bad = _toml(tmp_path, '[case]\nanchor = "taylor-green-abc"\n[knobs]\nRe = 3\n')
    assert cli.main(["certify", "--spec", str(bad), "--quick"]) == 1
    c = json.loads(capsys.readouterr().out)
    assert {k["name"]: k for k in c["checks"]}["spec.schema"]["verdict"] == "fail"
    monkeypatch.setenv("FLUIDCRAFT_HIDDEN", "1")
    assert cli.main(["certify", "taylor-green-abc", "--quick"]) == 1
    c = json.loads(capsys.readouterr().out)
    assert {k["name"]: k for k in c["checks"]}["env.declared"]["value"] == ["FLUIDCRAFT_HIDDEN"]
    with pytest.raises(SystemExit):
        cli.main(["certify", "oscillating-cylinder-2d", "--spec",
                  str(_toml(tmp_path, '[case]\nanchor = "taylor-green-abc"\n', "other.toml"))])


def test_score_with_spec_records_knobs(capsys, tmp_path):
    p = _toml(tmp_path, '[case]\nanchor = "taylor-green-abc"\n[knobs]\ngrids_3d = [8, 16]\n')
    out = tmp_path / "score.json"
    assert cli.main(["score", "--spec", str(p), "--quick", "--out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["knobs"]["values"]["grids_3d"] == [8, 16] and rep["knobs"]["sources"]["grids_3d"] == "spec"
    assert [g["n"] for g in rep["spatial_3d"]["grids"]] == [8, 16]
    capsys.readouterr()
    # the stored report keeps its knobs: certify --report records them
    assert cli.main(["certify", "taylor_green_abc.run", "--report", str(out)]) == 0
    c = json.loads(capsys.readouterr().out)
    assert c["subject"]["spec"]["grids_3d"] == [8, 16] and c["subject"]["spec_source"]["knobs"]["grids_3d"] == "report"


def test_info_lists_the_knobs(capsys):
    assert cli.main(["info", "oscillating-cylinder-2d", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    names = [k["name"] for k in out["knobs"]]
    assert "case" in names and next(k for k in out["knobs"] if k["name"] == "case")["env"] == "FLUIDCRAFT_OSCILLATING_CYLINDER_CASE"


# ---- envelopes in the catalogue, distance, advise version 2 -----------------------------------------------------

def test_catalogue_envelopes_are_the_generated_ones():
    for e in catalogue.cases():
        assert "envelope" in e, e["id"]
        assert json.loads(json.dumps(e["envelope"])) == json.loads(json.dumps(envelope.of_entry(
            e, envelope.declared_for(e)))), e["id"]
    by = {e["id"]: e for e in catalogue.cases()}
    assert by["oscillating-cylinder-2d"]["envelope"]["knobs"]["shift"] == [True]
    assert by["chip-micropillars-3d"]["envelope"]["regime"] == {"Re": [1128.0, 1128.0]}
    assert by["schaefer-turek-2d"]["envelope"]["resolution"]["min_judged"] == 2
    assert by["cube-natural-convection-3d"]["envelope"]["regime"] == {"Ra": [1e4, 1e6]}


def test_envelope_command(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE", "re35kc1")
    assert cli.main(["envelope", "oscillating-cylinder-2d", "--quick"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["spec"]["case"] == "re35kc1" and out["trust"]["envelope"] == "outside"
    assert out["variant"]["regime"] == {"Re": 35.0, "KC": 1.0}


def test_steps_from_the_time_step_limits():
    from fluidcraft.harness import cost

    s = cost.steps(10.0, 1 / 64, 100.0, 3)                  # convective: 0.25 h
    assert s["limit"] == "convective" and s["steps"] == math.ceil(10.0 / (0.25 / 64))
    s = cost.steps(10.0, 1 / 512, 20.0, 3)                  # viscous: h^2 Re / 6 < 0.25 h
    assert s["limit"] == "viscous" and s["dt"] == pytest.approx((1 / 512) ** 2 * 20.0 / 6)
    assert cost.sigma(2) == 0.25


def test_cost_fit_per_path_from_recorded_runs():
    from fluidcraft.harness import cost

    pts = cost.recorded_points()
    heat = pts["step3d+Heat3D"]
    assert sorted(p["ns"] for p in heat) == [7.9, 9.1, 9.8]
    m = cost.fit(heat)
    assert m["kind"] == "fit a + b / N" and m["a"] > 0 and m["b"] > 0
    assert m["a"] + m["b"] / 8388608 == pytest.approx(9.8, rel=0.05)
    one = cost.fit(pts["step3d+Deform3D"])
    assert one["kind"] == "single point" and one["min_ns"] == one["max_ns"] == 25.7
    assert "reference 2D" in pts and "reference 3D" in pts and "reference nested grids" in pts


def test_quote_prices_and_ladder():
    from fluidcraft.harness import cost

    entry = catalogue.find("chip-micropillars-3d")
    q = cost.quote({"cells": 1.68e7, "steps": 1.0e5}, entry)
    f = q["finest"]
    assert f["gpu_hours"] == pytest.approx(1.0e5 * 1.68e7 * f["ns_per_cell_step"] * 1e-9 / 3600)
    assert f["gpu_hours_range"][0] <= f["gpu_hours"] <= f["gpu_hours_range"][1]
    lad = q["ladder"]
    # 3D with steps ~ 1/h: 1 + 1.5^-4 + 1.5^-8 = 1.22 at a constant cost per cell-step; more where the fit
    # charges small grids more per cell
    assert 1 + 1.5 ** -4 + 1.5 ** -8 - 1e-9 <= lad["factor_over_finest"] < 1.5
    q = cost.quote({"cells": 2.0e6, "cells_per_length": 128, "T": 10, "Re": 20}, catalogue.find("sphere-re100-3d"))
    assert q["finest"]["steps"]["limit"] in ("viscous", "convective") and q["ladder"]["gpu_hours"] > 0
    assert q["path"] == "reference 3D" and q["cost_model"]["points"] >= 3     # sphere, 3D-1Z, 3D-3Z on record
    q = cost.quote({"cells": 2.0e7, "steps": 1000}, catalogue.find("left-heart-3d"))
    assert q["cost_model"]["kind"] == "single point" and "single point" in q["note"]


def test_advise_shows_the_version_2_quote(capsys):
    r = advise.advise({"geometry": "micropillars", "dim": 3, "heat": "conjugate", "cells": 3.0e7, "steps": 1e5})
    assert r["matches"][0]["cost_v2"]["ladder"]["gpu_hours"] > 0
    text = advise.render(r)
    assert "3-grid ladder" in text and "finest grid" in text and "cost model (step3d+Heat3D" in text
    assert cli.main(["cost", "quote", "chip-micropillars-3d", "--cells", "1.68e7", "--steps", "1e5"]) == 0
    assert "3-grid ladder" in capsys.readouterr().out


def test_cost_calibrate_is_labelled_measured_here(tmp_path, capsys):
    f = tmp_path / "cal.json"
    assert cli.main(["cost", "calibrate", "--cells-per-side", "16", "--steps", "2", "--file", str(f)]) == 0
    cal = json.loads(f.read_text(encoding="utf-8"))
    assert cal["label"] == "measured here" and cal["ns_per_cell_step"] > 0 and cal["cells"] == 16 ** 3
    from fluidcraft.harness import cost

    q = cost.quote({"cells": 1e6, "steps": 1000}, catalogue.find("sphere-re100-3d"), cal)
    assert q["here"]["label"] == "measured here"


# ---- spec gates for fluidcraft gate ----------------------------------------------------------------------------

def test_s0_gate_rows(tmp_path):
    from fluidcraft.harness import spec_gates

    bad = _toml(tmp_path, '[case]\nanchor = "oscillating-cylinder-2d"\n[knobs]\nL = 7.75\nd = [15]\n', "b3.toml")
    rows = {r["name"]: r for r in spec_gates.rows_for(str(bad))}
    assert rows["spec.schema"]["verdict"] == "pass" and rows["spec.layout"]["verdict"] == "fail"
    assert "not a whole number of cells" in rows["spec.layout"]["note"]
    broken = _toml(tmp_path, '[case]\nanchor = "oscillating-cylinder-2d"\n[knobs]\nRe = 1\n', "b3b.toml")
    assert {r["name"]: r for r in spec_gates.rows_for(str(broken))}["spec.schema"]["verdict"] == "fail"
    good = _toml(tmp_path, '[case]\nanchor = "taylor-green-abc"\n[run]\nquick = true\n', "b1.toml")
    rows = spec_gates.rows_for(str(good), run=True)
    health = [r for r in rows if r["name"] == "run.health"]
    assert health and all(r["verdict"] == "pass" for r in health)
    assert any(r["name"] == "run.reference" and r["verdict"] == "pass" for r in rows)


def test_case_new_writes_a_loadable_case_toml(tmp_path, capsys):
    f = tmp_path / "osc" / "case.toml"
    assert cli.main(["case", "new", "oscillating-cylinder-2d", str(f)]) == 0
    text = f.read_text(encoding="utf-8")
    assert '# case = "re100kc5"' in text and "# dir" not in text
    cs = spec.load(f)
    assert cs.anchor == "oscillating-cylinder-2d" and cs.knobs == {} and cs.quick is True
    with pytest.raises(SystemExit):
        cli.main(["case", "new", "oscillating-cylinder-2d", str(f)])        # never overwrites
    capsys.readouterr()


def test_quick_price_from_the_recorded_quick_certificates():
    from fluidcraft.harness import cost

    for cid in ("taylor-green-abc", "oscillating-cylinder-2d", "schaefer-turek-2d", "chip-micropillars-3d", "eel-3d"):
        q = cost.quote({}, catalogue.find(cid))["quick"]
        assert q["hardware"] == "H200" and q["seconds"] > 0 and q["gpu_hours"] == pytest.approx(q["seconds"] / 3600)
    assert "no quick run on record" in cost.quote({}, catalogue.find("left-heart-3d"))["quick"]["note"]
    assert any("quick:" in line for line in cost.render(cost.quote({}, catalogue.find("taylor-green-abc"))))


def test_h200_calibration_on_record():
    from fluidcraft.harness import cost

    base = cost.calibration_h200()
    assert base["device"] == "NVIDIA H200" and base["cells_per_side"] == 128 and 0 < base["ns_per_cell_step"] < 10
    here = dict(base, ns_per_cell_step=4 * base["ns_per_cell_step"], device="cpu")
    q = cost.quote({"cells": 2.0e6, "steps": 1000}, catalogue.find("sphere-re100-3d"), here)
    assert q["here"]["factor"] == pytest.approx(4.0) and q["here"]["finest_hours"] == pytest.approx(
        4.0 * q["finest"]["gpu_hours"])


# ---- integration findings: the anchor's own settings, and geometry parameters against the anchor's shape ---------

def _quick_stub(case):
    seen = {}

    def run(quick=False, spec=None):
        from fluidcraft.ref import ops

        seen["scheme"] = ops.convection_name(None)
        seen["spec"] = spec
        return {"case": case, "quick": quick, "results": [{"c_d": 1.0}], "convection_default": seen["scheme"],
                "checks": {"ran": True, "final_states_finite": True}, "passed": True}

    return run, seen


def test_anchor_quick_certificate_runs_with_the_recorded_scheme():
    run, seen = _quick_stub("oscillating_cylinder_2d.run")
    entry = catalogue.find("oscillating-cylinder-2d")
    c = certify.run_case(run, "oscillating_cylinder_2d.run", True, entry, oscillating_cylinder_2d.KNOBS["run"], convection_set=False)
    s = c["subject"]
    assert seen["spec"]["conv"] == "central" and seen["spec"]["shift"] is True
    assert s["spec"]["conv"] == "central" and s["spec_source"]["knobs"]["conv"] == "catalogue anchor"
    assert s["spec_source"]["knobs"]["shift"] == "catalogue anchor"
    assert c["trust"]["envelope"] == "inside" and c["verdict"] == "pass" and "E4" not in c["trust"]["evidence"]
    # the user's scheme wins, and is measured honestly
    run2, seen2 = _quick_stub("oscillating_cylinder_2d.run")
    d = certify.run_case(run2, "oscillating_cylinder_2d.run", True, entry, oscillating_cylinder_2d.KNOBS["run"], convection_set=True)
    assert seen2["spec"]["conv"] is None and d["trust"]["envelope"] == "outside"
    assert any("convection quick" in r for r in d["trust"]["reasons"])
    # a scheme set in the case.toml is the user's too
    cs = spec.parse({"case": {"anchor": "oscillating-cylinder-2d"}, "knobs": {"conv": "quick"}})
    run3, seen3 = _quick_stub("oscillating_cylinder_2d.run")
    certify.run_case(run3, "oscillating_cylinder_2d.run", True, entry, oscillating_cylinder_2d.KNOBS["run"], case_spec=cs, convection_set=False)
    assert seen3["spec"]["conv"] == "quick"


def test_anchor_without_a_scheme_knob_runs_under_the_recorded_default():
    run, seen = _quick_stub("schaefer_turek_2d.run")
    entry = catalogue.find("schaefer-turek-2d")
    c = certify.run_case(run, "schaefer_turek_2d.run", True, entry, schaefer_turek_2d.KNOBS["run"], convection_set=False)
    assert seen["scheme"] == "central" and c["run"]["convection_default"] == "central"
    s = c["subject"]
    assert s["spec"]["convection"] == "central" and s["spec_source"]["knobs"]["convection"] == "catalogue anchor"
    assert c["trust"]["envelope"] == "inside"                                # quick grid: the case's own quick mode
    assert c["trust"]["distance"]["resolution"]["status"] == "the case's quick grid"
    run2, seen2 = _quick_stub("schaefer_turek_2d.run")
    d = certify.run_case(run2, "schaefer_turek_2d.run", True, entry, schaefer_turek_2d.KNOBS["run"], convection_set=True)
    assert seen2["scheme"] == "quick" and d["subject"]["spec_sha256"] != s["spec_sha256"]
    assert d["trust"]["envelope"] == "outside"


def test_geometry_parameters_against_the_anchors_shape():
    pytest.importorskip("fluidcraft.geometry.case_geometry")
    entry = catalogue.find("oscillating-cylinder-2d")
    env = envelope.of_entry(entry, oscillating_cylinder_2d.KNOBS["run"])

    def cls(block):
        res = knobs.resolve(oscillating_cylinder_2d.KNOBS["run"], {"shift": True, "conv": "central", "d": [64, 128]}, False, {})
        geo = certify._geometry(block, "oscillating_cylinder_2d.run")
        ops = certify._operators(oscillating_cylinder_2d.KNOBS["run"], res.values, None)
        return envelope.trust(entry, env, certify._variant(oscillating_cylinder_2d.KNOBS["run"], res, "projection", ops, geo, False,
                                                            "oscillating_cylinder_2d.run"))

    assert cls({"program": "cylinder2d"})["envelope"] == "inside"
    t = cls({"program": "cylinder2d", "params": {"diameter": 1.1}})
    assert t["envelope"] == "adjacent" and t["distance"]["geometry"]["relative_change"]["diameter"] == \
        pytest.approx(0.1)
    assert cls({"program": "cylinder2d", "params": {"diameter": 1.2}})["envelope"] == "outside"
    t = cls({"program": "naca4_2d"})
    assert t["envelope"] == "outside" and "different_program" in t["distance"]["geometry"]


def test_host_identity_is_salted_and_stable(tmp_path, monkeypatch):
    import hashlib
    import platform

    from fluidcraft.harness import hostid

    monkeypatch.setattr(hostid, "SALT_FILE", tmp_path / "host_salt")
    monkeypatch.setattr(hostid, "_SALT", None)
    first = hostid.host_id()
    assert (tmp_path / "host_salt").stat().st_size == 32
    assert first == hostid.host_id() and len(first) == 12
    assert first != hashlib.sha256(platform.node().encode()).hexdigest()[:12]      # not the bare hash of the name
    monkeypatch.setattr(hostid, "_SALT", None)
    assert hostid.host_id() == first                                                 # the salt is read back
    monkeypatch.setattr(hostid, "SALT_FILE", tmp_path / "other" / "host_salt")
    monkeypatch.setattr(hostid, "_SALT", None)
    assert hostid.host_id() != first                                                 # another salt, another id
    cert_hw = certificate.hardware_of({"host": "some-node"})
    assert cert_hw["host_hash"] == hostid.host_id("some-node") != hashlib.sha256(b"some-node").hexdigest()[:12]
