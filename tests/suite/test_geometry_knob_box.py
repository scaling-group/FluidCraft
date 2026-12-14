"""The geometry gates measure a body in the box its case.toml's knobs give (B22: box and reference length).

Found in the agent trial: "the same Re for a sphere 15% larger" is ``reference_length = "body"`` with
``diameter = 1.15``, which runs the case scaled with the body; the clearance gate must then see the scaled box,
not the case's own. Without knobs, or with the case's reference length, the box stays the case's."""

from pathlib import Path

import pytest

from fluidcraft.geometry import case_geometry, gates


def _toml(tmp_path: Path, name: str, knobs: str, diameter: float) -> Path:
    p = tmp_path / "cases" / name / "case.toml"
    p.parent.mkdir(parents=True)
    p.write_text('[case]\nanchor = "sphere-re100-3d"\nlevel = 1\n\n' + (f"[knobs]\n{knobs}\n\n" if knobs else "")
                 + f'[geometry]\nprogram = "sphere3d"\nparams = {{ diameter = {diameter} }}\n', encoding="utf-8")
    return p


def _clearance(result: dict) -> dict:
    return next(c for c in result["checks"] if c["name"] == "geom.clearance")


def test_default_layouts_unchanged():
    a = case_geometry.find("sphere-re100-3d")
    plain, spec = a.layouts(True)[0], a.for_spec(True, {}, None)[0]
    assert (plain.h, plain.hi, plain.frame) == (spec.h, spec.hi, spec.frame)
    assert spec.reference_frame is None


def test_body_reference_length_scales_the_box(tmp_path):
    body = gates.check_toml(_toml(tmp_path, "b", 'reference_length = "body"', 1.15), quick=True, nonce="00" * 8)
    case = gates.check_toml(_toml(tmp_path, "c", "", 1.15), quick=True, nonce="00" * 8)
    # on the case's length the 15% larger sphere is too close to the side walls; scaled with the body it is not
    assert _clearance(case)["verdict"] == "fail"
    assert _clearance(body)["verdict"] == "pass"
    assert body["grid"]["h"] == pytest.approx(case["grid"]["h"] * 1.15)
    assert body["grid"]["box"][1][1] == pytest.approx(case["grid"]["box"][1][1] * 1.15)
    # in body lengths the scaled run has the case's own clearance
    ref = gates.check_toml(_toml(tmp_path, "r", "", 1.0), quick=True, nonce="00" * 8)
    for side, v in _clearance(ref)["value"]["over_length"].items():
        assert _clearance(body)["value"]["over_length"][side] == pytest.approx(v, rel=1e-6)


def test_box_knobs_reach_the_gate(tmp_path):
    wide = gates.check_toml(_toml(tmp_path, "w", "lateral = 8.0", 1.15), quick=True, nonce="00" * 8)
    assert _clearance(wide)["verdict"] == "pass"
    assert wide["grid"]["box"][1][1] > 7.0
