"""case_info lists the knobs a case.toml may set (found in the agent trial: agents read the bench module's source
to learn which quantities a case lets them change and which stay fixed)."""

from pathlib import Path

from fluidcraft.agent.tools import Toolbox

ROOT = Path(__file__).resolve().parents[2]


def test_case_info_lists_the_knobs():
    r = Toolbox(root=ROOT).case_info("sphere-re100-3d")
    names = [k["name"] for k in r["knobs"]]
    assert {"re", "reference_length", "lateral", "d"} <= set(names)
    ref = next(k for k in r["knobs"] if k["name"] == "reference_length")
    assert ref["default"] == "case" and "body" in ref["choices"] and ref["doc"]


def test_case_info_of_a_report_only_entry_has_no_knobs():
    r = Toolbox(root=ROOT).case_info("settling-sphere-3d")
    assert r["knobs"] == []
