"""The command-line entry point (fluidcraft.cli): case discovery over the whole bench package, ``list``, and how
``score`` resolves a case name. Discovery imports every bench module, so these tests also catch a module that no
longer imports on the CPU."""

import json
from collections.abc import Mapping

import pytest

from fluidcraft import cli


@pytest.fixture(scope="module")
def tables():
    return cli.discover_tables()


@pytest.fixture(scope="module")
def registry():
    return cli.discover_cases()


def test_discovery_reads_every_mapping_table(tables):
    assert "cli" not in tables and "eel_movie_3d" not in tables
    for mod in ("schaefer_turek_2d", "chip_micropillars_3d", "cylinder_shear_2d", "hinged_leaflet_2d",
                "rigid3d_lockstep"):
        assert mod in tables, mod
    assert all(isinstance(c, Mapping) for c in tables.values())
    # modules whose CASES is a list or a tuple hold sub-run tables and are not cases of this entry point
    for mod in ("left_heart_3d", "multigpu_poisson3d"):
        assert mod not in tables, mod


def test_every_case_is_registered_qualified_and_callable(tables, registry):
    for mod, cases in tables.items():
        for case, run in cases.items():
            assert registry[f"{mod}.{case}"] is run
            assert callable(run)


def test_names_defined_twice_need_the_module(tables, registry):
    dup = cli.ambiguous_names(tables)
    # every case module names its main entry run; wall_shift is the one other entry of two modules (two checks)
    assert {"run", "wall_shift"} <= set(dup)
    assert {"cylinder_shear_2d", "hinged_leaflet_2d", "chip_micropillars_3d"} <= set(dup["run"])
    assert dup["run"] == sorted(dup["run"])
    st, tc = "schaefer_turek_2d_wall_shift", "taylor_couette_2d_wall_shift"
    assert sorted(dup["wall_shift"]) == [st, tc]
    assert "run" not in registry and "wall_shift" not in registry
    assert registry["cylinder_shear_2d.run"] is not registry["hinged_leaflet_2d.run"]
    assert registry[f"{st}.wall_shift"] is not registry[f"{tc}.wall_shift"]
    with pytest.raises(KeyError, match=f"{st}.wall_shift, {tc}.wall_shift"):
        cli.resolve(registry, "wall_shift", tables)
    assert cli.resolve(registry, f"{tc}:wall_shift", tables) == f"{tc}.wall_shift"
    assert cli.resolve(registry, "chip_micropillars_3d.run", tables) == "chip_micropillars_3d.run"


def test_unique_names_resolve_bare(tables, registry):
    assert registry["V1"] is tables["rigid3d_lockstep"]["V1"]
    assert registry["chip_micropillars_3d.run"] is tables["chip_micropillars_3d"]["run"]
    assert cli.resolve(registry, "V3", tables) == "V3"
    with pytest.raises(KeyError, match="unknown case"):
        cli.resolve(registry, "NO-SUCH-CASE", tables)


def test_list_command(capsys, tables):
    assert cli.main(["list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == sum(len(c) for c in tables.values())
    by_id = {r["id"]: r for r in rows}
    assert by_id["rigid3d_lockstep.V3"]["bare"] and not by_id["chip_micropillars_3d.run"]["bare"]
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "rigid3d_lockstep.V1  (V1)\n" in out and "chip_micropillars_3d.run\n" in out


def test_score_rejects_an_ambiguous_name(capsys):
    with pytest.raises(SystemExit) as ex:
        cli.main(["score", "wall_shift"])
    assert ex.value.code == 2
    assert "schaefer_turek_2d_wall_shift.wall_shift, taylor_couette_2d_wall_shift.wall_shift" in capsys.readouterr().err
