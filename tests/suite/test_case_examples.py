"""The two case.toml examples under ``cases/`` (oscillating-cylinder-re35, sphere-larger): both case.toml files parse against the catalogue and their knob
declarations, and ``fluidcraft envelope`` places them in the classes their READMEs state (nothing runs)."""

import json
from pathlib import Path

import pytest

from fluidcraft import cli
from fluidcraft.harness import spec

CASES = Path(__file__).resolve().parents[2] / "cases"
SPHERE = CASES / "sphere-larger" / "case.toml"
CYLINDER = CASES / "oscillating-cylinder-re35" / "case.toml"
needs_cases = pytest.mark.skipif(not SPHERE.exists(), reason="the case.toml examples under cases/ are not here")


@needs_cases
def test_examples_parse():
    s = spec.load(SPHERE)
    assert (s.anchor, s.bench, s.level) == ("sphere-re100-3d", "sphere_3d.run", 1)
    assert s.geometry == {"program": "sphere3d", "params": {"diameter": 1.1}}
    c = spec.load(CYLINDER)
    assert (c.anchor, c.bench, c.level) == ("oscillating-cylinder-2d", "oscillating_cylinder_2d.run", 1)
    assert c.knobs == {"case": "re35kc1"} and c.geometry is None


def _envelope(path, capsys):
    assert cli.main(["envelope", "--spec", str(path), "--quick"]) == 0
    return json.loads(capsys.readouterr().out)


@needs_cases
def test_sphere_example_is_adjacent(capsys):
    pytest.importorskip("fluidcraft.geometry.case_geometry")
    out = _envelope(SPHERE, capsys)
    assert out["catalogue_id"] == "sphere-re100-3d" and out["problems"] == []
    assert out["trust"]["envelope"] == "adjacent"
    assert out["trust"]["distance"]["geometry"]["relative_change"]["diameter"] == pytest.approx(0.1)


@needs_cases
def test_cylinder_example_is_outside(capsys, monkeypatch):
    monkeypatch.delenv("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE", raising=False)
    out = _envelope(CYLINDER, capsys)
    assert out["catalogue_id"] == "oscillating-cylinder-2d" and out["problems"] == []
    assert out["spec"]["case"] == "re35kc1" and out["variant"]["regime"] == {"Re": 35.0, "KC": 1.0}
    assert out["trust"]["envelope"] == "outside"
