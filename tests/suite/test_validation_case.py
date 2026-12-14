"""``advise`` names the validation case of a new problem: the same main physics and Re, Ra, Pr within a factor of
3 of a validated catalogue case (the shape may differ), or says that there is none."""

from fluidcraft.harness import advise


def _vc(query):
    return advise.advise(query)["validation_case"]


def test_a_problem_inside_the_factor_lands_on_a_validated_case():
    vc = _vc("2D cylinder at Re 150, vortex shedding")
    assert vc["id"] == "cylinder-re100-2d" and vc["anchor"] == "cylinder-re100-2d"   # the one with options wins a tie
    n = vc["match"]["numbers"][0]
    assert n["key"] == "Re" and n["factor"] == 1.5 and n["within"]


def test_the_new_anchors_give_options_to_problems_that_land_on_them():
    vc = _vc("3D sphere at Re 150, steady wake")
    assert vc["id"] == "sphere-re100-3d" and vc["anchor"] == "sphere-re100-3d" and "options" in vc["words"]
    vc = _vc("a 2D cylinder oscillating in fluid at rest, Re 100")
    assert vc["id"] == "oscillating-cylinder-2d" and vc["anchor"] == "oscillating-cylinder-2d"


def test_outside_the_factor_or_other_physics_has_no_validation_case():
    vc = _vc("heated cylinder in oil cross-flow, Re 30, Pr 50")
    assert vc["id"] is None and "factor of 3" in vc["words"] and "OpenFOAM" in vc["words"]
    assert any("Pr 50 is 5.0 times outside" in r for r in vc["nearest"]["reasons"])
    assert _vc("2D cylinder at Re 1000")["id"] is None                       # 10 times above Re 100; an airfoil is not a cylinder
    assert _vc("fish swimming at Re 5000")["id"] is None                     # 5 times above the airfoil's Re 1000


def test_water_and_swimmers_land_on_the_new_cases():
    assert _vc("heated cylinder in water cross-flow, Re 30, Pr 7")["id"] == "heated-cylinder-2d"
    vc = _vc("fish swimming at Re 2000")
    assert vc["id"] == "naca0012-2d" and "airfoil standing in for the swimmer" in vc["words"]


def test_the_rule_itself():
    e = {"id": "x", "title": "x", "status": "validated", "regime": {"Re": [100, 100]},
         "physics": {"dim": 2, "family": "bluff-body", "body": "fixed", "heat": "none"}}
    ok = advise.validation_match(e, {"geometry": "cylinder", "dim": 2, "Re": 300, "body": "fixed", "heat": "none"})
    assert ok["usable"] and ok["numbers"][0]["factor"] == 3.0               # 3 times is in
    assert not advise.validation_match(e, {"Re": 301, "heat": "none"})["usable"]
    assert not advise.validation_match(e, {"Re": 100, "dim": 3, "heat": "none"})["usable"]
    assert not advise.validation_match(e, {"Re": 100, "heat": "forced"})["usable"]
    assert not advise.validation_match(e, {"Re": 100, "body": "self-propelled", "heat": "none"})["usable"]
    assert not advise.validation_match(dict(e, status="report-only"), {"Re": 100, "heat": "none"})["usable"]


def test_heated_is_read_as_heat_transfer():
    assert advise.parse_description("a heated cylinder at Re 20")["heat"] == "forced"
