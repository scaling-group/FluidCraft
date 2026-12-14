"""B22's knobs: the declaration, the default path, the knobs a run passes on, and a body on its own length."""

import math

import numpy as np
import pytest

from fluidcraft.cases.flows import sphere_3d
from fluidcraft.harness import knobs

KNOBS = sphere_3d.KNOBS["run"]
SPHERE_115 = {"program": "sphere3d", "params": {"diameter": 1.15}}


def test_declaration():
    names = [k.name for k in KNOBS]
    assert names == ["re", "reference_length", "lateral", "length", "upstream", "d", "walls"]
    vals = knobs.values(KNOBS, None, quick=False, environ={})
    assert vals == {"re": 100.0, "reference_length": "case", "lateral": 6.0, "length": 16.0, "upstream": 4.0,
                    "d": (16, 24, 32), "walls": ("standard", "shift")}
    assert knobs.values(KNOBS, None, quick=True, environ={})["d"] == (8,)
    by_name = {k.name: k for k in KNOBS}
    assert by_name["re"].recorded == (100.0, 300.0)
    assert by_name["d"].role == "resolution" and by_name["d"].judged_min == 16
    assert knobs.regime_of(KNOBS, vals) == {"Re": 100.0}
    described = {d["name"]: d for d in knobs.describe(KNOBS)}
    assert described["re"]["scales_with_length"] == "derived from the values"
    assert knobs.declared_env(KNOBS) == ()


def test_re_scales_with_the_body_only_on_the_case_length():
    re = {k.name: k for k in KNOBS}["re"]
    assert knobs.length_exponents(re, {"reference_length": "case"}) == {"Re": 1.0}
    assert knobs.length_exponents(re, {"reference_length": "body"}) == {}


def test_spec_values_and_layout():
    vals = knobs.values(KNOBS, {"re": 115, "lateral": 8, "walls": ["shift"], "d": [16]}, quick=False, environ={})
    assert vals["re"] == 115.0 and vals["lateral"] == 8.0 and vals["walls"] == ("shift",)
    with pytest.raises(ValueError):
        knobs.values(KNOBS, {"walls": ["no-shift"]}, environ={})
    with pytest.raises(ValueError):
        knobs.values(KNOBS, {"reference_length": "chord"}, environ={})
    assert sphere_3d.LAYOUT["run"](dict(vals, lateral=6.1)) == ["lateral x d = 6.1 x 16 is not a whole number of cells"]
    assert sphere_3d.LAYOUT["run"](vals) == []


def test_default_end_time():
    assert sphere_3d.default_t_end(100) == sphere_3d.T_END[100] and sphere_3d.default_t_end(300.0) == sphere_3d.T_END[300]
    assert sphere_3d.default_t_end(115.0) == sphere_3d.T_END[100] and sphere_3d.default_t_end(250.0) == sphere_3d.T_END[300]


def test_body_length():
    assert sphere_3d.body_length({"program": "sphere3d"}) == 1.0
    assert sphere_3d.body_length(SPHERE_115) == 1.15


def test_body_length_without_a_declared_length(tmp_path):
    src = (sphere_3d.Path(sphere_3d.__file__).resolve().parents[2] / "geometry" / "shapes" / "sphere3d.py").read_text(
        encoding="utf-8")
    (tmp_path / "geometry.py").write_text(src.replace('LENGTH = "diameter"\n', ""), encoding="utf-8")
    assert sphere_3d.body_length({"program": str(tmp_path / "geometry.py"), "params": {"diameter": 1.15}}) is None


class _Calls:
    """Stands in for ``simulate`` and ``summarize``: records the arguments, returns a finite steady row."""

    def __init__(self, c_d=1.2):
        self.calls, self.c_d = [], c_d

    def simulate(self, *args, **kwargs):
        log = kwargs.pop("log", None)          # the run's progress lines (not a physics argument)
        assert log is None or callable(log)
        self.calls.append((args, kwargs))
        out = {"finite": True, "max_div": 0.0, "steady": {"c_d": self.c_d}}
        if "geometry" in kwargs:
            out["geometry"] = {"program": kwargs["geometry"]["program"]}
        return out

    @staticmethod
    def summarize(sim):
        return dict(sim, steady=dict(sim["steady"]))


@pytest.fixture
def calls(monkeypatch):
    c = _Calls()
    monkeypatch.setattr(sphere_3d, "simulate", c.simulate)
    monkeypatch.setattr(sphere_3d, "summarize", c.summarize)
    return c


@pytest.mark.parametrize("quick", [True, False])
def test_default_path_passes_what_it_passed_before(calls, quick):
    """spec=None and the spec of the defaults call simulate as the case did before the knobs: Re 100, no box
    arguments, standard then shifted, every grid of the ladder (quick: d 8 for 2 time units)."""
    levels = (8,) if quick else sphere_3d.LEVELS
    expected = [((d, 100.0, 2.0 if quick else None), {"wall_shift": s}) for s in (False, True) for d in levels]
    out = sphere_3d.run(quick=quick)
    assert calls.calls == expected and "reference_length" not in out
    calls.calls.clear()
    spec = knobs.resolve(KNOBS, {}, quick=quick, environ={}).as_spec()
    sphere_3d.run(quick=quick, spec=spec)
    assert calls.calls == expected


def test_knobs_reach_the_run(calls):
    sphere_3d.run(quick=False, spec={"re": 300, "lateral": 12, "length": 24, "upstream": 6, "d": [16], "walls": ["shift"]})
    assert calls.calls == [((16, 300.0, None), {"wall_shift": True, "lateral": 12.0, "length": 24.0,
                                                "upstream": 6.0})]


def test_a_sphere_of_the_case_length_adds_nothing(calls):
    for mode in ("case", "body"):
        out = sphere_3d.run(quick=True, spec={"reference_length": mode, "geometry": {"program": "sphere3d"}})
        assert "reference_length" not in out and "c_d_body_area" not in out["rows"][0]["steady"]
        assert all("length_unit" not in kw for _, kw in calls.calls)


def test_larger_body_on_the_case_length(calls):
    out = sphere_3d.run(quick=True, spec={"geometry": SPHERE_115})
    assert all("length_unit" not in kw and kw["geometry"] == SPHERE_115 for _, kw in calls.calls)
    ref = out["reference_length"]
    assert ref["mode"] == "case" and ref["ratio"] == pytest.approx(1.15)
    assert ref["re_case_length"] == 100.0 and ref["re_body_length"] == pytest.approx(115.0)
    row = out["rows"][0]["steady"]
    assert row["c_d"] == 1.2 and row["c_d_body_area"] == pytest.approx(1.2 / 1.15 ** 2)


def test_larger_body_on_its_own_length(calls):
    out = sphere_3d.run(quick=True, spec={"reference_length": "body", "geometry": SPHERE_115})
    assert all(kw["length_unit"] == pytest.approx(1.15) for _, kw in calls.calls)
    assert all(args[1] == 100.0 for args, _ in calls.calls)
    ref = out["reference_length"]
    assert ref["mode"] == "body" and ref["coefficients_on"] == "body"
    assert ref["re_body_length"] == 100.0 and ref["re_case_length"] == pytest.approx(100.0 / 1.15)
    assert out["rows"][0]["steady"]["c_d_body_area"] == 1.2


def test_unit_needs_a_geometry_program():
    with pytest.raises(ValueError, match="geometry program"):
        sphere_3d.simulate(4, 100, t_end=0.1, length_unit=1.15)


def test_scaled_sphere_on_its_own_length_is_the_case_scaled():
    """A sphere 15% larger, run on its own length, is the case's sphere scaled: the same coefficients (to
    rounding of the scaled coordinates) on the same grid in body units."""
    pytest.importorskip("jax")
    import jax

    jax.config.update("jax_enable_x64", True)
    plain = sphere_3d.simulate(4, 100, t_end=0.5)
    scaled = sphere_3d.simulate(4, 100, t_end=0.5, geometry=SPHERE_115, length_unit=1.15)
    assert scaled["length_unit"] == 1.15 and scaled["lengths"] == plain["lengths"]
    assert scaled["geometry"]["params"]["centre"] == pytest.approx([1.15 * x for x in plain["centre"]])
    assert np.allclose(scaled["c_d"], plain["c_d"], rtol=1e-9, atol=1e-12)
    assert math.isfinite(scaled["c_d"][-1])
