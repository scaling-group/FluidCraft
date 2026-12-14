"""Hardware tiers (A: H200-class GPU with the CUDA layer, B: another NVIDIA GPU with it, C: no CUDA layer): what
the gates, the certificates and plan do on each. Every test runs on the CPU; tier C is forced with
FLUIDCRAFT_TIER=C where the machine has the CUDA layer."""

from __future__ import annotations

import os

import pytest

from fluidcraft.harness import certificate, gate_pipeline, plan, tier
from fluidcraft.harness.operators import gates as op
from fluidcraft.harness.compose import manifest as mf
from fluidcraft.harness.compose import evidence as l2run
from fluidcraft.harness.compose import verdicts as vd

REPO = op.find_root(os.path.dirname(__file__))


@pytest.fixture
def tier_c(monkeypatch):
    """A machine with no NVIDIA GPU (what the judge finds by itself)."""
    monkeypatch.delenv("FLUIDCRAFT_TIER", raising=False)
    monkeypatch.setattr(tier, "nvidia_gpus", lambda: ())
    monkeypatch.setattr(tier, "_driver_nodes", lambda: False)
    monkeypatch.setattr(tier, "_jax_gpu", lambda: ("cpu", None, None))


@pytest.fixture
def h200_broken(monkeypatch):
    """An H200 machine whose CUDA layer does not load, in a process that sees only the CPU through JAX."""
    monkeypatch.delenv("FLUIDCRAFT_TIER", raising=False)
    monkeypatch.setattr(tier, "nvidia_gpus", lambda: (("NVIDIA H200", "9.0"),))
    monkeypatch.setattr(tier, "_jax_gpu", lambda: ("cpu", None, None))          # JAX_PLATFORMS=cpu
    monkeypatch.setattr(tier, "_device_layer", lambda: (False, "ImportError: broken build"))


def test_tier_c_is_detected_and_named(tier_c):
    t = tier.detect()
    assert t["tier"] == "C" and t["device_layer"] is False and t["backend"] and tier.reference_only_here()


def test_review_1_6_an_h200_with_a_broken_layer_is_tier_a_and_never_defers(h200_broken):
    t = tier.detect()
    assert t["tier"] == "A" and t["device_layer"] is False and "broken" in t["why"]
    assert not tier.reference_only_here()
    row = tier.device_only_na(certificate.check("compose.lockstep", None, None, "n/a", gate="L2", note="x"))
    assert "device_only" not in row
    assert vd.verdict([_row("compose.manifest", "pass"), row], ["compose.manifest", "compose.lockstep"])         == "incomplete"


def test_review_2_a_forced_tier_c_on_a_gpu_machine_is_recorded_and_never_passes(h200_broken, monkeypatch):
    monkeypatch.setenv("FLUIDCRAFT_TIER", "C")
    t = tier.detect()
    assert t["tier"] == "C" and t["forced"] and t["machine_gpu"] and "machine tier A" in t["why"]
    assert not tier.reference_only_here()


def test_review_3_device_only_flags_from_a_candidate_count_only_without_a_gpu(h200_broken):
    planted = dict(_row("compose.lockstep", "n/a"), device_only=True)        # as a candidate's child could send
    rows = tier.honoured([_row("compose.manifest", "pass"), planted])
    assert not any(r.get("device_only") for r in rows)
    levels = {"compose.manifest": {"required": True}, "compose.lockstep": {"required": True}}
    assert gate_pipeline._required(levels, rows, []) == ["compose.lockstep"]
    crit = {"device": {"paths": ["core3d"]}}
    base = [op.row(g, None, None, "pass", gate=g) for g in op.required({}) if g != "perf.step"] +         [op.row("perf.step.ref", 1.0, "recorded", "pass", gate="perf.step")]
    lock = dict(op.row("cuda.lockstep", None, "a CUDA device", "n/a", gate="cuda.lockstep"), device_only=True)
    assert op.summarize(base + [lock], crit)[1] == "incomplete"


def test_review_9_the_own_reason_is_kept(tier_c):
    row = tier.device_only_na(certificate.check("cuda.lockstep", None, None, "n/a", gate="g",
                                                note="ImportError: no module"))
    assert row["note"].startswith(tier.NO_DEVICE) and "ImportError: no module" in row["note"]


def _row(name, verdict, device_only=False):
    r = certificate.check(name, None, None, verdict, gate="L2")
    return dict(r, device_only=True, note=tier.NO_DEVICE) if device_only else r


def test_l2_verdict_reference_pass_only_for_device_only_gaps(tier_c):
    req = ["compose.manifest", "compose.lockstep"]
    assert vd.verdict([_row("compose.manifest", "pass"), _row("compose.lockstep", "n/a", True)], req) \
        == tier.REFERENCE_PASS
    # an ordinary n/a (tiers A and B: the lockstep is required) stays incomplete
    assert vd.verdict([_row("compose.manifest", "pass"), _row("compose.lockstep", "n/a")], req) == "incomplete"
    assert vd.verdict([_row("compose.manifest", "fail"), _row("compose.lockstep", "n/a", True)], req) == "fail"


def test_compose_gate_on_the_cpu_passes_on_the_reference_layer(tier_c):
    """The level-2 example composition (a heated cylinder with buoyancy) without the CUDA layer: the device stages
    are n/a with the reason, the conservation checks run on the reference twin, the verdict says so."""
    path = REPO / "cases" / "compose-cylinder-heat" / "compose.toml"
    ev = l2run.evidence(path, steps=3, seed=7, root=REPO)
    assert ev["no_device_layer"] and ev["environment"]["tier"] == "C" and "reference_run" in ev
    ev["files"] = [("cases/compose-cylinder-heat/compose.toml", "A")]     # the change as the judge would list it
    ev["regress"] = []                      # the affected tests and entries are their own (long) stage
    rep = l2run.report(ev)
    by = {c["name"]: c for c in rep["checks"]}
    for name in ("compose.recipe", "compose.lockstep", "compose.repeat"):
        assert by[name]["verdict"] == "n/a" and by[name]["note"].startswith(tier.NO_DEVICE)
    assert by["compose.invariants"]["verdict"] == "pass" and "reference twin" in by["compose.invariants"]["note"]
    assert rep["verdict"] == tier.REFERENCE_PASS
    assert rep["device_lockstep"]["run"] is False and "CI" in rep["device_lockstep"]["where"]
    assert rep["hardware"]["tier"] == "C"


def test_review_4_compose_check_on_tier_c_stays_incomplete(tier_c):
    path = REPO / "cases" / "compose-cylinder-heat" / "compose.toml"
    ev = l2run.evidence(path, check_only=True)
    rep = l2run.report(ev, check_only=True)
    assert rep["verdict"] == "incomplete" and "manifest" in rep["note"]


def test_review_5_a_failed_probe_keeps_the_machine_scaling(monkeypatch):
    from fluidcraft.harness import cost

    monkeypatch.setattr(cost, "calibration_here", lambda path=None: {"ns_per_cell_step": 30.0})
    monkeypatch.setattr(cost, "calibration_h200", lambda: {"ns_per_cell_step": 10.0})
    c = {"tier": "C", "device": "cpu", "backend": "cpu", "device_layer": False}
    p = plan.plan(1, spec_path=REPO / "cases" / "sphere-larger" / "case.toml", tier=c,
                  probe_report={"rows": []})                       # the probe gave nothing to scale by
    assert any(n.startswith("probe:") for n in p["notes"])
    assert all("scaled to this machine" in r["basis"] for r in p["stages"] if r["stage"] != "session")


def test_gate_certificate_says_reference_layer_and_names_what_did_not_run(tier_c):
    rows = [_row("compose.manifest", "pass"), _row("compose.invariants", "pass"),
            _row("compose.lockstep", "n/a", True)]
    levels = {"compose.manifest": {"required": True}, "compose.lockstep": {"required": True}}
    assert gate_pipeline._required(levels, rows, []) == []
    assert gate_pipeline._deferred(rows) == ["compose.lockstep"]
    cert = certificate.assemble(level=2, subject={}, anchor=None, trust=None, provenance={}, hardware={},
                                run={}, checks=rows, required=[], mode="gate", source="gate",
                                device_deferred=gate_pipeline._deferred(rows))
    assert cert["verdict"] == tier.REFERENCE_PASS and certificate.EXIT[cert["verdict"]] == 0
    assert cert["device_lockstep"]["not_run"] == ["compose.lockstep"]
    assert gate_pipeline.EXIT[tier.REFERENCE_PASS] == 0


def test_the_level_1_path_is_unchanged():
    rows = [_row("ran", "pass"), _row("finite", "pass"), _row("errors", "pass"), _row("spec.schema", "pass"),
            _row("env.declared", "pass")]
    cert = certificate.assemble(level=1, subject={}, anchor=None, trust=None, provenance={}, hardware={},
                                run={}, checks=rows, mode="quick")
    assert cert["verdict"] == "pass" and "device_lockstep" not in cert
    # an ordinary n/a of a required gate is still missing
    levels = {"compose.lockstep": {"required": True}}
    assert gate_pipeline._required(levels, [_row("compose.lockstep", "n/a")], []) == ["compose.lockstep"]


def test_operator_summary_defers_the_device_gates_on_tier_c(tier_c):
    crit = {"device": {"paths": ["core3d"]}}
    base = [op.row(g, None, None, "pass", gate=g) for g in op.required({}) if g != "perf.step"] + \
        [op.row("perf.step.ref", 1.0, "recorded", "pass", gate="perf.step")]
    lock = op.row("cuda.lockstep", None, "a CUDA device with the 3D core", "n/a", gate="cuda.lockstep")
    summary, verdict = op.summarize(base + [dict(lock, device_only=True)], crit)
    assert verdict == tier.REFERENCE_PASS and summary["device_deferred"] == ["cuda.lockstep"]
    summary, verdict = op.summarize(base + [lock], crit)       # tiers A and B: required
    assert verdict == "incomplete" and summary["required_missing"] == ["cuda.lockstep"]


def test_plan_scales_the_record_by_this_machines_calibration(monkeypatch):
    from fluidcraft.harness import cost

    a = plan.plan(2, compose="cases/compose-cylinder-heat/compose.toml",
                  tier={"tier": "A", "device": "NVIDIA H200", "backend": "gpu", "device_layer": True})
    monkeypatch.setattr(cost, "calibration_here", lambda path=None: {"ns_per_cell_step": 40.0})
    monkeypatch.setattr(cost, "calibration_h200", lambda: {"ns_per_cell_step": 10.0})
    c = plan.plan(2, compose="cases/compose-cylinder-heat/compose.toml",
                  tier={"tier": "C", "device": "cpu", "backend": "cpu", "device_layer": False})
    assert c["tier"]["tier"] == "C"
    ra, rc = a["stages"][0], c["stages"][0]
    assert abs(rc["estimate_s"] - 4 * ra["estimate_s"]) < 0.5 and "scaled to this machine" in rc["basis"]
    monkeypatch.setattr(cost, "calibration_here", lambda path=None: None)
    n = plan.plan(2, compose="cases/compose-cylinder-heat/compose.toml",
                  tier={"tier": "C", "device": "cpu", "backend": "cpu", "device_layer": False})
    assert any("cost calibrate" in x for x in n["notes"]) and "tier C" in n["message"]


def test_plan_says_what_a_stage_needs_in_memory_and_never_refuses(monkeypatch):
    from fluidcraft import _status

    monkeypatch.setattr(_status, "memory_fit", lambda cells, stage=None: {"fits": False, "needs_gb": 60.0,
                                                                         "have_gb": 8.0}, raising=False)
    assert plan.memory_fit(10 ** 7)["needs_gb"] == 60.0
    monkeypatch.delattr(_status, "memory_fit")
    assert plan.memory_fit(10 ** 7) is None                # no estimate in this build: nothing said


def test_tables_name_the_new_verdict():
    assert tier.REFERENCE_PASS in certificate.SAYS
    assert op.EXIT[tier.REFERENCE_PASS] == 0 and tier.REFERENCE_PASS in op.SAYS
    assert mf.table()["required"]
