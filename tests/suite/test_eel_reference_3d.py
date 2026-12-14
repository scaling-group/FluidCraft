"""The literature speeds stored for carling and kern_fast (fluidcraft.cases.bodies.eel_reference_3d.SWIM_REFERENCE) are those of the notes."""

from fluidcraft.cases.bodies import eel_reference_3d


def test_swim_reference_matches_the_literature_notes():
    expected = {"carling": {"kern2006": 0.40, "dorschner2017": 0.415},
                "kern_fast": {"kern2006": 0.47, "bergmann2016": 0.51, "bhalla2014_figure": 0.455}}
    for gait, values in expected.items():
        ref = eel_reference_3d.SWIM_REFERENCE[gait]
        assert {k: v for k, v in ref.items() if k != "range"} == values
        assert ref["range"] == [min(values.values()), max(values.values())]
