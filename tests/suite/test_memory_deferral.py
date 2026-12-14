"""Regression cases too large for this GPU (the L2 regress stage): the builder's own memory refusal defers the case
when the judge's process sees a GPU smaller than the case needs; a claim it cannot confirm, or a crash, fails."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fluidcraft.harness import certificate, gate_pipeline, tier
from fluidcraft.harness.compose import evidence as l2run
from fluidcraft.harness.compose import verdicts as vd

PLAN = {"tests": [], "catalogue": ["chip-micropillars-3d", "coldplate-hotspot-3d", "cube-natural-convection-3d"]}


def _ev(runs):
    return {"affected": PLAN, "regress": runs}


def _deferred(case, needs):
    return {"what": f"catalogue {case}", "status": "deferred: memory", "needs_gb": needs, "have_gb": 12.0}


NEEDS = {"chip-micropillars-3d": 31.0, "coldplate-hotspot-3d": 24.0}


def test_a_confirmed_memory_refusal_defers_the_case(monkeypatch):
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 12.0)
    monkeypatch.setattr(tier, "case_needs_gb", NEEDS.get)        # the judge's own capacity estimate
    runs = [_deferred("chip-micropillars-3d", 31.0), _deferred("coldplate-hotspot-3d", 24.0),
            {"what": "catalogue cube-natural-convection-3d", "status": "pass"}]
    row = vd.gate_regress(_ev(runs), {})
    assert row["verdict"] == "pass" and [d["case"] for d in row["memory_deferred"]] == \
        ["chip-micropillars-3d", "coldplate-hotspot-3d"]
    assert "does not fit this GPU (needs about 31 GB, has 12 GB); runs on a larger GPU or in CI" in row["note"]
    others = [certificate.check("compose.manifest", None, None, "pass", gate="L2")]
    v = vd.verdict(others + [row], ["compose.manifest", "regress.affected"])
    assert v == "pass (2 regression cases deferred: too large for this GPU)" and tier.is_pass(v)


def test_a_claim_the_judge_cannot_confirm_fails(monkeypatch):
    monkeypatch.setattr(tier, "case_needs_gb", NEEDS.get)
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 80.0)        # the case fits this GPU after all
    row = vd.gate_regress(_ev([_deferred("chip-micropillars-3d", 31.0)]), {})
    assert row["verdict"] == "fail" and "does not confirm" in row["note"] and "memory_deferred" not in row
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: None)        # no GPU seen by the judge
    assert vd.gate_regress(_ev([_deferred("chip-micropillars-3d", 31.0)]), {})["verdict"] == "fail"
    # a candidate claims a huge need, but the judge's own estimate fits: fail
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 12.0)
    monkeypatch.setattr(tier, "case_needs_gb", lambda case: 6.0)
    assert vd.gate_regress(_ev([_deferred("chip-micropillars-3d", 999.0)]), {})["verdict"] == "fail"
    # a build without the capacity model cannot confirm any refusal
    monkeypatch.setattr(tier, "case_needs_gb", lambda case: None)
    row = vd.gate_regress(_ev([_deferred("chip-micropillars-3d", 31.0)]), {})
    assert row["verdict"] == "fail" and "no capacity model" in row["note"]


def test_a_real_out_of_memory_crash_still_fails(monkeypatch):
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 12.0)
    monkeypatch.setattr(tier, "case_needs_gb", NEEDS.get)
    crash = {"what": "catalogue chip-micropillars-3d", "status": "fail (no certificate (exit 1))"}
    row = vd.gate_regress(_ev([crash, _deferred("coldplate-hotspot-3d", 24.0)]), {})
    assert row["verdict"] == "fail" and "memory_deferred" not in row
    assert vd.verdict([row], ["regress.affected"]) == "fail"


def test_the_certificate_records_the_deferred_cases():
    rows = [certificate.check("compose.manifest", None, None, "pass", gate="L2")]
    deferred = [{"case": "chip-micropillars-3d", "needs_gb": 31.0, "have_gb": 12.0}]
    cert = certificate.assemble(level=2, subject={}, anchor=None, trust=None, provenance={}, hardware={}, run={},
                                checks=rows, required=[], mode="gate", source="gate", regression_deferred=deferred)
    assert cert["verdict"] == "pass (1 regression case deferred: too large for this GPU)"
    assert cert["regression_deferred"] == deferred and "deferred" in cert["says"]
    assert tier.is_pass(cert["verdict"]) and not tier.is_pass("incomplete")
    assert gate_pipeline.EXIT.get(cert["verdict"]) is None                     # the exit comes from is_pass: 0


def test_the_regress_runner_reads_the_builders_refusal(monkeypatch, tmp_path):
    from fluidcraft.harness import catalogue

    monkeypatch.setattr(catalogue, "load", lambda: {"cases": [{"id": "chip-micropillars-3d", "bench_case": "chip_micropillars_3d.run",
                                                               "quick": True}]})

    def fake_run(argv, cwd=None, capture_output=True, text=True, **kw):
        if "--report-out" in argv:
            rep = Path(argv[argv.index("--report-out") + 1])
            rep.write_text(json.dumps({"passed": False, "refused": {"reason": "memory", "needs_gb": 31.0,
                                                                    "have_gb": 12.0, "free_gb": 10.5,
                                                                    "what": "h11 quick grid"}}), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 3, "", "")

    monkeypatch.setattr(l2run.subprocess, "run", fake_run)
    out = l2run.regress({"tests": [], "catalogue": ["chip-micropillars-3d"]}, tmp_path)
    assert out[0]["status"] == "deferred: memory" and out[0]["needs_gb"] == 31.0 and out[0]["have_gb"] == 12.0 and out[0]["free_gb"] == 10.5


def test_the_run_page_says_it_plainly(monkeypatch):
    from fluidcraft.agent import run_page

    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 12.0)
    monkeypatch.setattr(tier, "case_needs_gb", NEEDS.get)
    row = vd.gate_regress(_ev([_deferred("chip-micropillars-3d", 31.0),
                               {"what": "catalogue cube-natural-convection-3d", "status": "pass"}]), {})
    assert run_page.plain(row).endswith("all pass except chip-micropillars-3d, too large for this GPU (deferred).")
    line = run_page.verdict_line({"verdict": "pass (1 regression case deferred: too large for this GPU)"}, [row])
    assert line.startswith("Pass: every check that ran passed; 1 regression case deferred")


def test_an_unknown_or_unmeasured_case_is_never_deferred(monkeypatch):
    """capacity.case_needs_gb raising KeyError (unknown case) or returning None (no measured figure): the claim
    cannot be confirmed, so the case fails."""
    import sys
    import types

    fake = types.ModuleType("fluidcraft.capacity")

    def case_needs_gb(case, quick=True):
        if case == "chip-micropillars-3d":
            raise KeyError(case)
        return None if case == "coldplate-hotspot-3d" else 31.0

    fake.case_needs_gb = case_needs_gb
    monkeypatch.setitem(sys.modules, "fluidcraft.capacity", fake)
    import fluidcraft

    monkeypatch.setattr(fluidcraft, "capacity", fake, raising=False)
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 12.0)
    assert tier.case_needs_gb("chip-micropillars-3d") is None and tier.case_needs_gb("coldplate-hotspot-3d") is None
    for case in ("chip-micropillars-3d", "coldplate-hotspot-3d"):
        row = vd.gate_regress(_ev([_deferred(case, 31.0)]), {})
        assert row["verdict"] == "fail" and "memory_deferred" not in row, case
    row = vd.gate_regress(_ev([_deferred("cube-natural-convection-3d", 31.0)]), {})
    assert row["verdict"] == "pass" and row["memory_deferred"][0]["needs_gb"] == 31.0      # the real module's path


def test_the_judge_uses_the_builders_rule_of_nine_tenths_of_the_total(monkeypatch):
    monkeypatch.setattr(tier, "gpu_memory_gb", lambda: 48.0)            # an A40: refuse above 43.2 GB
    monkeypatch.setattr(tier, "case_needs_gb", lambda case: 44.0)
    assert vd.gate_regress(_ev([_deferred("coldplate-hotspot-3d", 44.0)]), {})["verdict"] == "pass"
    monkeypatch.setattr(tier, "case_needs_gb", lambda case: 43.0)       # fits under the rule: must not be refused
    row = vd.gate_regress(_ev([_deferred("coldplate-hotspot-3d", 43.0)]), {})
    assert row["verdict"] == "fail" and "0.9 x" in row["note"]
