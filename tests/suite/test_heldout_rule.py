"""The held-out order rule of the level-3 gate (``operator.heldout_verdict``) on the numbers of the saved study
(one H200 job: the gate's own draws over 200 nonces each for weno3, quick_minmod and quick): every draw at or above the window's low end, the lowest draw at or below its high end."""

from __future__ import annotations

from fluidcraft.harness.operators import gates as op

WINDOW = [1.85, 2.15]

# every gate run of the study where a single draw fell outside the window: (operator, nonce, {dim.norm: draws})
OUTSIDE_ONE_DRAW = [
    ("weno3", 8702841760561526164, {"2d.l2": [2.187, 2.01], "2d.linf": [2.831, 2.032], "3d.linf": [2.178, 2.009]}),
    ("weno3", 2762401702741209787, {"3d.linf": [2.216, 2.0]}),
    ("weno3", 4470631360740709853, {"2d.linf": [2.014, 2.185]}),
    ("weno3", 4173800537603764159, {"2d.linf": [1.995, 2.214]}),
    ("weno3", 299110837014147027, {"3d.linf": [2.228, 1.991]}),
    ("weno3", 3285564286418242372, {"3d.linf": [2.498, 1.997]}),
    ("weno3", 4236342362237729078, {"3d.linf": [1.99, 2.535]}),
    ("weno3", 6838309394154903026, {"3d.linf": [2.009, 2.225]}),
    ("weno3", 694844524271121482, {"3d.linf": [2.283, 2.138]}),
    ("weno3", 6586947674760848988, {"3d.linf": [1.971, 2.618]}),
    ("weno3", 3132962592274199766, {"3d.linf": [2.008, 2.312]}),
    ("weno3", 3133321341416279307, {"3d.linf": [2.154, 2.014]}),
    ("weno3", 869061192237395885, {"3d.linf": [2.01, 2.154]}),
    ("weno3", 2143931844941249683, {"3d.linf": [2.454, 2.009]}),
    ("weno3", 4015598221100084657, {"3d.linf": [1.978, 2.317]}),
    ("weno3", 2359269360507572838, {"3d.linf": [2.049, 2.287]}),
    ("weno3", 1604583969323940266, {"3d.linf": [2.273, 1.984]}),
    ("weno3", 5646014206772959699, {"3d.linf": [2.243, 1.999]}),
    ("quick_minmod", 3132962592274199766, {"3d.linf": [1.997, 2.153]}),
    ("quick_minmod", 5646014206772959699, {"3d.linf": [2.152, 1.995]}),
    # the laptop's failing draw (nonce 1517767525290405557, reproduced on CPU and H200)
    ("weno3", 1517767525290405557, {"3d.linf": [2.013, 2.227]}),
]


def test_correct_operators_pass_on_every_saved_run():
    for opt, nonce, groups in OUTSIDE_ONE_DRAW:
        for key, draws in groups.items():
            assert op.heldout_verdict(draws, WINDOW) == "pass", (opt, nonce, key, draws)


def test_a_wrong_operator_still_fails():
    assert op.heldout_verdict([1.02, 0.98], WINDOW) == "fail"          # first order where second is claimed
    assert op.heldout_verdict([1.6, 2.0], WINDOW) == "fail"            # one field below the low end
    assert op.heldout_verdict([2.6, 2.9], WINDOW) == "fail"            # never in the asymptotic range
    assert op.heldout_verdict([2.0, None], WINDOW) == "fail"           # a draw without an order
    assert op.heldout_verdict([], WINDOW) == "fail"


def test_the_window_itself_is_unchanged():
    import json
    from pathlib import Path

    crit = json.loads((Path(__file__).resolve().parents[2] / "cases" / "weno3" / "criteria.json").read_text(
        encoding="utf-8"))
    assert crit["order"]["heldout"]["window"] == WINDOW and crit["order"]["heldout"]["draws"] == 2
