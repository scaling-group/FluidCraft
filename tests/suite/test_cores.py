"""The core contract (fluidcraft.core): the projection core through the contract equals the direct calls bit for
bit; cores register themselves and bring their catalogue blocks; the ``--core`` switch of the command line.
Everything here runs on the CPU in under a minute."""

import json
import math
import types

import numpy as np
import pytest

from fluidcraft import core
from fluidcraft.cases.flows import schaefer_turek_2d
from fluidcraft import cli
from fluidcraft.cases.flows import taylor_green_abc as b1
from fluidcraft.cases.common import descriptions
from fluidcraft.harness import catalogue
from fluidcraft.ref.grid import Grid

from _catalogue_schema import CORE_REQUIRED, core_problems


# ---- the projection core behind the contract -------------------------------------------------------------------

def test_projection_core_equals_b2_simulate_bit_for_bit():
    case = descriptions.schaefer_turek_2d("2D-1")
    via = core.get("projection").run(case, None, t_end=0.3)
    direct = schaefer_turek_2d.simulate(-1, "2D-1", 0.3, scheme="bdim")
    scale = case.coefficient_scale()
    assert np.array_equal(via.forces["cylinder"][:, 0] * scale, direct["c_d"])
    assert np.array_equal(via.forces["cylinder"][:, 1] * scale, direct["c_l"])
    assert np.array_equal(via.pressure["delta_p"], direct["delta_p_series"][schaefer_turek_2d.SCORED_DELTA_P]["v"])
    for a, b in zip(via.fields["velocity"], direct["u_final"]):
        assert np.array_equal(a, b)


def test_projection_core_equals_b1_bit_for_bit():
    case = descriptions.taylor_green_2d(0.01, 0.25)
    via = core.get("projection").run(case, 16, convection="central")
    grid = Grid.periodic_box(16, 2)
    nsteps = max(1, math.ceil(0.25 * 1.0 / (0.25 * grid.h)))
    u, p, dt, _ = b1._simulate(grid, b1.FLOWS[2], 0.01, 0.25, nsteps, convection="central")
    assert via.steps == nsteps and via.dt == dt
    for a, b in zip(via.fields["velocity"], u):
        assert np.array_equal(a, np.asarray(b))
    assert np.array_equal(via.fields["pressure"], p)


def test_supports_says_why():
    proj = core.get("projection")
    assert proj.supports(descriptions.schaefer_turek_2d("2D-2")) is None
    assert "projection core runs" in proj.supports(descriptions.schaefer_turek_3d_1z())
    with pytest.raises(KeyError):
        core.get("spectral")


# ---- registration ------------------------------------------------------------------------------------------------

def test_the_default_core_comes_first_and_every_core_answers_to_its_name():
    assert core.NAMES[0] == core.DEFAULT == catalogue.DEFAULT_CORE == "projection"
    assert all(obj.name == name for name, obj in core.CORES.items())
    assert set(core.CATALOGUE_BLOCKS) <= set(core.NAMES) - {core.DEFAULT}
    assert catalogue.core_names() == core.NAMES


def test_an_installed_core_registers_itself_and_brings_its_catalogue_blocks(monkeypatch, tmp_path):
    class Spectral:
        name = "spectral"

        def supports(self, case):
            return None

        def run(self, case, resolution, t_end=None, **options):
            raise NotImplementedError

    entry = catalogue.find("taylor-green-abc")
    block = {k: entry[k] for k in CORE_REQUIRED}
    block.update(bench_case="spectral_cases.S1", entry="fluidcraft --core spectral score spectral_cases.S1")
    file = tmp_path / "spectral_catalogue.json"
    file.write_text(json.dumps({"blocks": {"taylor-green-abc": block}}), encoding="utf-8")
    plugin = types.SimpleNamespace(CORE=Spectral(), CATALOGUE_BLOCKS=file)
    point = types.SimpleNamespace(load=lambda: plugin)
    monkeypatch.setattr(core.metadata, "entry_points", lambda group: [point] if group == core.ENTRY_POINTS else [])
    cores, blocks = core._registered()
    assert "spectral" in cores and list(cores)[0] == "projection" and blocks["spectral"] == file
    doc = catalogue._load(str(catalogue.PATH), (("spectral", str(file)),))
    tg = next(e for e in doc["cases"] if e["id"] == "taylor-green-abc")
    view = catalogue.with_core(tg, "spectral")
    assert view["bench_case"] == "spectral_cases.S1" and view["core"] == "spectral" and "cores" not in view
    plugin.CORE = types.SimpleNamespace(name="projection")
    with pytest.raises(RuntimeError, match="two cores"):
        core._registered()


# ---- the catalogue and the command line ------------------------------------------------------------------------

def test_core_blocks_follow_the_schema():
    for e in catalogue.cases():
        assert core_problems(e) == [], e["id"]
        assert set(catalogue.cores_of(e)) <= set(core.NAMES)
    entry = catalogue.find("schaefer_turek_2d.run")
    assert catalogue.with_core(entry, None) is entry and catalogue.with_core(entry, "projection") is entry
    with pytest.raises(KeyError, match="no spectral core"):
        catalogue.with_core(catalogue.find("taylor-couette-2d"), "spectral")


def test_cli_core_projection_is_the_default(capsys):
    assert cli.main(["list"]) == 0
    default = capsys.readouterr().out
    assert cli.main(["--core", "projection", "list"]) == 0
    assert capsys.readouterr().out == default
