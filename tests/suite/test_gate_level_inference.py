"""The level of a change, inferred from the paths it touches (``fluidcraft gate`` without ``--scope``)."""

from fluidcraft.harness.gate_pipeline import infer_level
from fluidcraft.harness.gates import load_tables


def _level(paths, existing=()):
    table = load_tables()["levels"]
    return infer_level([(p, False) for p in paths], set(existing), table)


def test_no_change_is_level_0():
    assert _level([]) == 0


def test_a_case_spec_and_its_geometry_program_are_level_1():
    assert _level(["cases/my-case/case.toml", "cases/my-case/geometry.py"]) == 1


def test_a_composition_is_level_2():
    assert _level(["cases/my-composition/compose.toml"]) == 2


def test_the_lowest_level_that_holds_every_path_wins():
    assert _level(["cases/my-case/case.toml", "cases/my-composition/compose.toml"]) == 2


def test_a_path_no_level_allows_gives_3():
    assert _level(["pyproject.toml"]) == 3
