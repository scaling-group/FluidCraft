"""The regime axis of the envelope distance with a body of another length: the effective numbers
(``scales_with_length`` of a knob), the class they give, and the envelopes the catalogue stores."""

import json

import pytest

from fluidcraft.harness import catalogue, envelope, knobs
from fluidcraft.harness.knobs import Knob


def _toy():
    return [Knob("re", "float", default=100.0, recorded=(100.0,), regime=lambda v: {"Re": v},
                 scales_with_length={"Re": 1}),
            Knob("kc", "float", default=5.0, recorded=(5.0,), regime=lambda v: {"KC": v},
                 scales_with_length={"KC": -1}),
            Knob("basis", "str", default="case", choices=("case", "body")),
            Knob("gr", "float", default=1e4, regime=lambda v: {"Gr": v},
                 scales_with_length=lambda vals: {"Gr": 3} if vals.get("basis") == "case" else {})]


def test_without_a_ratio_the_regime_is_unchanged():
    ks = _toy()
    vals = knobs.values(ks, None, environ={})
    for ratio in (None, 1.0):
        regime, by_knob, scaled = knobs.regime_at_length(ks, vals, ratio)
        assert regime == knobs.regime_of(ks, vals) and scaled == {}
        assert by_knob == {k.name: knobs.regime_of([k], vals) for k in ks if knobs.regime_of([k], vals)}


def test_numbers_scale_with_their_declared_powers():
    ks = _toy()
    vals = knobs.values(ks, None, environ={})
    regime, by_knob, scaled = knobs.regime_at_length(ks, vals, 1.15)
    assert regime == {"Re": 115.0, "KC": pytest.approx(5.0 / 1.15), "Gr": pytest.approx(1e4 * 1.15 ** 3)}
    assert by_knob["re"] == {"Re": 115.0}
    assert scaled["re"]["Re"] == {"value": 100.0, "effective": 115.0, "exponent": 1.0, "length_ratio": 1.15}
    on_body = knobs.values(ks, {"basis": "body"}, environ={})
    regime, _, scaled = knobs.regime_at_length(ks, on_body, 1.15)
    assert regime["Gr"] == 1e4 and "gr" not in scaled


def _sphere_fixed():
    entry = catalogue.find("sphere-re100-3d")
    return entry, entry["envelope"]


def _variant(diameter, mode="case", quick=True):
    from fluidcraft.cases.flows import sphere_3d
    from fluidcraft.harness import certify

    pytest.importorskip("fluidcraft.geometry.case_geometry")
    spec = {"reference_length": mode, "geometry": {"program": "sphere3d", "params": {"diameter": diameter}}}
    res = knobs.resolve(sphere_3d.KNOBS["run"], spec, quick=quick, environ={})
    geometry = certify._geometry(res.extra["geometry"], "sphere_3d.run")
    return certify._variant(sphere_3d.KNOBS["run"], res, "projection", {"convection": "central"}, geometry, quick,
                             "sphere_3d.run")


def test_the_case_length_gives_the_effective_re():
    v = _variant(1.15)
    assert v["regime"] == {"Re": 115.0} and v["regime_by_knob"] == {"re": {"Re": 115.0}}
    assert v["regime_from_length"]["re"]["Re"]["value"] == 100.0
    entry, env = _sphere_fixed()
    t = envelope.trust(entry, env, v)
    assert t["distance"]["regime"]["Re"] == pytest.approx(0.0607, abs=1e-4)
    assert t["distance"]["regime_from_length"]["Re"]["effective"] == 115.0
    assert t["envelope"] == "outside"
    assert any("Re 0.0607 decades out (with the body's length)" in r for r in t["reasons"])


def test_ten_percent_stays_adjacent():
    entry, env = _sphere_fixed()
    t = envelope.trust(entry, env, _variant(1.1))
    assert t["distance"]["regime"]["Re"] == pytest.approx(0.0414, abs=1e-4)
    assert t["envelope"] == "adjacent"


def test_re_set_and_body_larger_are_two_changes():
    from fluidcraft.cases.flows import sphere_3d
    from fluidcraft.harness import certify

    spec = {"re": 105.0, "geometry": {"program": "sphere3d", "params": {"diameter": 1.05}}}
    res = knobs.resolve(sphere_3d.KNOBS["run"], spec, quick=True, environ={})
    geometry = certify._geometry(res.extra["geometry"], "sphere_3d.run")
    v = certify._variant(sphere_3d.KNOBS["run"], res, "projection", {"convection": "central"}, geometry, True, "sphere_3d.run")
    assert v["regime"]["Re"] == pytest.approx(110.25)
    entry, env = _sphere_fixed()
    t = envelope.trust(entry, env, v)
    assert t["distance"]["regime_from_length"]["Re"]["value_decades"] > 0
    assert t["envelope"] == "outside"


def test_the_body_length_keeps_re():
    v = _variant(1.15, mode="body")
    assert v["regime"] == {"Re": 100.0} and "regime_from_length" not in v
    entry, env = _sphere_fixed()
    t = envelope.trust(entry, env, v)
    assert t["distance"]["regime"] == {"Re": 0.0} and "regime_from_length" not in t["distance"]
    assert t["envelope"] == "outside" and t["reasons"] == ["geometry parameters changed by up to 15%"]


def test_the_anchor_sphere_is_inside():
    v = _variant(1.0, quick=False)
    entry, env = _sphere_fixed()
    t = envelope.trust(entry, env, v)
    assert t["envelope"] == "inside" and "regime_from_length" not in v


def test_class_rules():
    base = {"knobs_outside_recorded": [], "composition": [], "operators": [],
            "resolution": {"status": "inside the recorded ladder"}}
    geo = {"program": "sphere3d", "relative_change": {"diameter": 0.1}}
    with_length = dict(base, regime={"Re": 0.0414}, geometry=geo, regime_from_length={"Re": {"value_decades": 0.0}})
    assert envelope.classify(with_length)[0] == "adjacent"
    # the knob's own value moved too: two changes
    both = dict(with_length, regime_from_length={"Re": {"value_decades": 0.02}})
    assert envelope.classify(both)[0] == "outside"
    # the same offset not explained by the body's length is a second change
    assert envelope.classify(dict(base, regime={"Re": 0.0414}, geometry=geo))[0] == "outside"
    # a number moved with the length beyond 0.3 decades
    far = dict(with_length, regime={"Re": 0.35})
    assert envelope.classify(far)[0] == "outside"
    # regime-only and geometry-only rules as before
    assert envelope.classify(dict(base, regime={"Re": 0.2}, geometry=None))[0] == "adjacent"
    assert envelope.classify(dict(base, regime={"Re": 0.0}, geometry=geo))[0] == "adjacent"


def test_stored_envelopes_are_the_generated_ones():
    stored = {e["id"]: e["envelope"] for e in catalogue.cases()}
    generated = json.loads(json.dumps(envelope.generate()))
    assert generated == stored
    for cid, re in (("sphere-re100-3d", 100.0), ("sphere-re300-3d", 300.0)):
        env = stored[cid]
        assert env["regime"] == {"Re": [re, re]} and env["regime_by_knob"] == {"re": {"Re": [re, re]}}
        assert env["resolution"] == {"knob": "d", "recorded": [16, 32], "min_judged": 16}


def test_cli_envelope_of_a_larger_sphere(tmp_path, capsys):
    pytest.importorskip("fluidcraft.geometry.case_geometry")
    from fluidcraft import cli

    toml = tmp_path / "case.toml"
    toml.write_text('[case]\nanchor = "sphere-re100-3d"\nbench = "sphere_3d.run"\nlevel = 1\n\n[geometry]\n'
                    'program = "sphere3d"\nparams = { diameter = 1.15 }\n', encoding="utf-8")
    assert cli.main(["envelope", "--spec", str(toml), "--quick"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["variant"]["regime"] == {"Re": 115.0}
    assert out["trust"]["distance"]["regime"]["Re"] == pytest.approx(0.0607, abs=1e-4)
    assert out["trust"]["envelope"] == "outside"


def test_envelope_main_parses_its_arguments():
    with pytest.raises(SystemExit) as e:
        envelope.main(["--help"])
    assert e.value.code == 0
