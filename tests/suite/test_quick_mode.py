"""The quick verdict of fluidcraft (fluidcraft.cases.common.quick_run): it runs and stays finite."""

import numpy as np

from fluidcraft.cases.common import field_snapshots, quick_run
from fluidcraft.ref.grid import Grid


def test_verdict_keeps_only_stability_checks_and_moves_the_rest():
    report = {"checks": {"drag_within_0.01": False, "finite": True, "repeat_bitwise": True,
                         "conserves_momentum": True, "order": False}, "passed": False}
    out = quick_run.verdict(report, [])
    assert out["checks"] == {"ran": True, "finite": True, "repeat_bitwise": True, "conserves_momentum": True}
    assert out["passed"] is True
    assert out["full_size_checks"] == report["checks"] and out["full_size_passed"] is False


def test_a_failed_kept_check_or_a_non_finite_state_fails():
    assert quick_run.verdict({"checks": {"finite": False}, "passed": False}, [])["passed"] is False
    states = [{"case": "X", "name": "a", "finite": True}, {"case": "X", "name": "b", "finite": False}]
    assert quick_run.verdict({"checks": {}, "passed": True}, states)["passed"] is False


def test_finiteness_must_be_observed():
    out = quick_run.verdict({"checks": {"order": True}, "passed": True}, [])
    assert out["checks"]["finiteness_observed"] is False and out["passed"] is False
    ok = quick_run.verdict({"checks": {}, "passed": True}, [{"case": "X", "name": "a", "finite": True}])
    assert ok["passed"] is True and ok["checks"]["final_states_finite"] is True


def test_listed_result_keys_observe_finiteness():
    report = {"case": "taylor_green_abc.run", "checks": {"order": False}, "passed": False,
              "rows": [{"l2_u": 1e-3, "l2_p": 2e-3, "st": float("nan")}, {"l2_u": [1e-4, 2e-4]}]}
    out = quick_run.verdict(report, [])
    assert out["checks"] == {"ran": True, "results_finite": True} and out["passed"] is True
    report["rows"][1]["l2_u"][1] = float("inf")
    assert quick_run.verdict(report, [], "taylor_green_abc.run")["checks"]["results_finite"] is False
    assert quick_run.finite_under({"a": {"b": 1.0}}, ("missing",)) == (True, 0)


def test_excluded_variant_stays_in_the_report_but_not_in_the_verdict(monkeypatch):
    monkeypatch.setitem(quick_run.FINITE_KEYS, "XV", ("l2_u", "torque"))
    monkeypatch.setitem(quick_run.EXCLUDED, "XV", {"constrain_eps2": "NaN on every grid"})
    rows = [{"variant": "once", "l2_u": 1e-3, "torque": 1.0},
            {"variant": "constrain_eps2", "l2_u": float("nan"), "torque": float("nan")}]
    out = quick_run.verdict({"case": "XV", "checks": {}, "passed": True, "grids": rows}, [])
    assert out["passed"] is True and "constrain_eps2" in out["quick_excluded"]
    assert np.isnan(out["grids"][1]["l2_u"])
    rows[0]["l2_u"] = float("nan")
    assert quick_run.verdict({"case": "XV", "checks": {}, "passed": True, "grids": rows}, [])["passed"] is False


def test_watch_records_saved_states_without_writing(monkeypatch):
    monkeypatch.delenv(field_snapshots.ENV, raising=False)
    grid = Grid.periodic_box(4, 2)
    assert not field_snapshots.enabled()
    with quick_run.watch() as states:
        assert field_snapshots.enabled()
        assert field_snapshots.save("X", "good", grid, (np.zeros(grid.shape),) * 2, p=np.zeros(grid.shape)) is None
        bad = np.zeros(grid.shape)
        bad[0, 0] = np.nan
        field_snapshots.save("X", "bad", grid, (bad, np.zeros(grid.shape)))
    assert [s["finite"] for s in states] == [True, False]
    assert not field_snapshots.enabled() and not quick_run.watching()
