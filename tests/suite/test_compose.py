"""L2 of the harness (fluidcraft.harness.compose): the composition manifest, its static check, the recipe check, the
verdicts of the gates, and (on a GPU with the CUDA layer) the whole gate of the two example compositions and of
the deliberately wrong ones under ``cases/compose-*``."""

import json
from pathlib import Path

import numpy as np
import pytest

from fluidcraft.harness.compose import invariants, lockstep, manifest as mf, verdicts as vd

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "cases"
HEAT = CASES / "compose-cylinder-heat" / "compose.toml"
TWO = CASES / "compose-two-leaflets" / "compose.toml"
TWO_CONTROLLED = CASES / "compose-two-leaflets-controlled" / "compose.toml"
SLOT = CASES / "compose-wrong-slot" / "compose.toml"
needs_cases = pytest.mark.skipif(not HEAT.exists(), reason="the example compositions under cases/ are not here")


def _comp(points, args=None, cls="heat3d.Heat3D"):
    return mf.parse({"composition": {"name": "t", "step": "step3d.Flow3D", "setup": "m.n:f", "reference": "r"},
                     "modules": [{"cls": cls, "points": points, "args": args or {}}]})


def test_table_points_are_the_recipe_order():
    tab = mf.table()
    pts = tab["points"]
    assert pts[0] == "pre-step" and pts[1] == "scalar 1" and pts[-2] == "scalar 2" and pts[-1] == "post-step"
    assert len(pts) == 4 + 2 * 10 and len(set(pts)) == len(pts)
    for info in tab["modules"].values():
        assert set(info["allowed"]) <= set(pts) and set(info["required"]) <= set(info["allowed"])
    for g in tab["required"]:
        assert g in tab["gates"]


def test_expand_patterns():
    pts = mf.table()["points"]
    assert mf.expand("flow * couple", pts) == ["flow 1 couple", "flow 2 couple"]
    assert mf.expand("scalar *", pts) == ["scalar 1", "scalar 2"]
    assert mf.expand("flow 3 couple", pts) == []


def test_manifest_check_finds_the_wrong_slot_and_the_missing_coupling():
    good = mf.check_manifest(_comp(["scalar *", "flow * pre-stage", "post-step"], {"buoyancy": True}))
    assert good["problems"] == [] and good["invariants"] == ["divergence", "heat_balance"]
    slot = mf.check_manifest(_comp(["scalar *", "flow * couple", "post-step"], {"buoyancy": True}))
    assert any("flow 1 couple" in p and "not one temperature records at" in p for p in slot["problems"])
    assert any("buoyancy is on" in p for p in slot["problems"])
    off = mf.check_manifest(_comp(["scalar *", "flow * pre-stage", "post-step"], {"buoyancy": False}))
    assert any("buoyancy, which is off" in p for p in off["problems"])
    missing = mf.check_manifest(_comp(["scalar 1", "post-step"], {}))
    assert any("required point 'scalar 2'" in p for p in missing["problems"])
    assert mf.check_manifest(_comp(["post-step"], cls="nope.Nope"))["problems"]


def test_manifest_limits_and_window_rule():
    five = [{"kind": "hinged_box"}] * 5
    r = mf.check_manifest(_comp(["pre-step", "post-step"], {"bodies": five}, cls="rigid3d.Rigid3D"))
    assert any("at most 4" in p for p in r["problems"])
    spheres = [{"kind": "sphere"}] * 2
    r = mf.check_manifest(_comp(["pre-step", "post-step"], {"bodies": spheres}, cls="rigid3d.Rigid3D"))
    assert any("12 unknowns" in p for p in r["problems"])
    r = mf.check_manifest(_comp(["pre-step", "post-step"], {}, cls="swim3d.Swim3D"))
    assert any("never a periodic box" in p for p in r["problems"])


def test_recipe_check():
    comp = _comp(["scalar *", "flow * pre-stage", "post-step"], {"buoyancy": True})
    lines = ["pre-step: time/begin", "scalar 1: temperature/stage1c", "flow 1 pre-stage: temperature/buoyancy1",
             "flow 1 candidate: momentum/predict", "flow 2 pre-stage: temperature/buoyancy2",
             "scalar 2: temperature/stage2c", "post-step: temperature/step_end"]
    assert mf.check_recipe(comp, lines)["problems"] == []
    uncoupled = [ln for ln in lines if "buoyancy" not in ln]
    assert any("declared points with no launch" in p for p in mf.check_recipe(comp, uncoupled)["problems"])
    assert any("did not join" in p for p in mf.check_recipe(comp, lines[3:4])["problems"])
    assert any("neither the step's nor declared" in p
               for p in mf.check_recipe(comp, lines + ["post-step: rigid/body_end"])["problems"])
    assert any("out of step order" in p for p in mf.check_recipe(comp, list(reversed(lines)))["problems"])


@needs_cases
def test_example_manifests():
    for p in sorted(CASES.glob("compose-*/compose.toml")):
        comp = mf.load(p)
        probs = mf.check_manifest(comp)["problems"]
        assert (probs != []) == (p == SLOT), (p, probs)


def test_rel_and_hash():
    a = np.arange(8.0).reshape(2, 4)
    assert lockstep.rel("temperature", a, a) == 0.0
    b = a.copy()
    b[1, 3] += 1e-3
    assert abs(lockstep.rel("temperature", b, a) - 1e-3 / 7.0) < 1e-15
    assert lockstep.rel("potential", a + 5.0, a) < 1e-15            # means removed
    m = np.zeros_like(a, dtype=bool)
    m[0] = True
    assert lockstep.rel("temperature", b, a, m) == 0.0
    f = {"x": lockstep.Field("velocity", (a, a)), "m": lockstep.Field("mask", m)}
    g = {"x": lockstep.Field("velocity", (a, b)), "m": lockstep.Field("mask", ~m)}
    assert lockstep.fields_hash(f) != lockstep.fields_hash(g)
    assert lockstep.fields_hash(f) == lockstep.fields_hash({"x": f["x"], "m": g["m"]})   # masks are not hashed


def test_noise_is_seeded_and_smooth():
    a = lockstep.noise(np.random.default_rng(1), (8, 8, 8), 0.1)
    b = lockstep.noise(np.random.default_rng(1), (8, 8, 8), 0.1)
    c = lockstep.noise(np.random.default_rng(2), (8, 8, 8), 0.1)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert float(np.max(np.abs(a))) <= 0.1 + 1e-15


def test_divergence_check_on_a_discrete_divergence_free_field():
    from fluidcraft.ref.grid import Grid

    grid = Grid.periodic_box(8, 3, 1.0)
    rng = np.random.default_rng(0)
    psi = [rng.standard_normal(grid.shape) for _ in range(3)]
    # u = curl psi with the divergence's own (forward) differences is discretely divergence free on a periodic grid
    d = lambda f, ax: (np.roll(f, -1, axis=ax) - f) / grid.h  # noqa: E731
    u = (d(psi[2], 1) - d(psi[1], 2), d(psi[0], 2) - d(psi[2], 0), d(psi[1], 0) - d(psi[0], 1))
    live = np.ones(grid.shape, dtype=bool)
    cur = {"u": lockstep.Field("velocity", u), "live": lockstep.Field("mask", live)}
    v = invariants.divergence({"grid": grid}, cur, cur)["value"]
    assert v < 1e-13
    cur["u"] = lockstep.Field("velocity", (u[0] + 1e-3 * psi[0], u[1], u[2]))
    assert invariants.divergence({"grid": grid}, cur, cur)["value"] > 1e-6


def _evidence(**over):
    ls = {"steps": 20, "start": {"seed": 1, "start_depends_on_seed": True}, "kinds": {"u": "velocity", "T": "temperature"},
          "max_rel": {"u": 1e-13, "T": 2e-13}, "iterations_equal": True, "hash": "a", "hash_again": "a",
          "repeat_bitwise": True,
          "rows": [{"rel": {"u": 1e-13, "T": 2e-13},
                    "invariants": {"divergence": {"value": 1e-10}, "heat_balance": {"value": 1e-11}}}]}
    ls.update(over.pop("lockstep", {}))
    ev = {"manifest": {"problems": [], "modules": {}, "invariants": ["divergence", "heat_balance"]},
          "recipe_check": {"problems": [], "observed": {}, "lines": 30}, "lockstep": ls,
          "files": [("cases/x/compose.toml", "A"), ("src/fluidcraft/cases/x.py", "A")],
          "affected": {"catalogue": [], "tests": []}, "regress": []}
    ev.update(over)
    return ev


def test_verdicts():
    tab = mf.table()
    by = lambda ev: {r["name"]: r["verdict"] for r in vd.rows(ev, tab)}  # noqa: E731
    assert set(by(_evidence()).values()) == {"pass"}
    assert vd.verdict(vd.rows(_evidence(), tab), tab["required"]) == "pass"
    assert by(_evidence(lockstep={"max_rel": {"u": 3e-6, "T": 1e-13}}))["compose.lockstep"] == "fail"
    assert by(_evidence(lockstep={"iterations_equal": False}))["compose.lockstep"] == "fail"
    assert by(_evidence(lockstep={"steps": 5}))["compose.lockstep"] == "fail"
    assert by(_evidence(lockstep={"start": {"seed": 1, "start_depends_on_seed": False}}))["compose.lockstep"] == "fail"
    assert by(_evidence(lockstep={"repeat_bitwise": False}))["compose.repeat"] == "fail"
    bad = _evidence(lockstep={"rows": [{"rel": {"u": 0.0, "T": 0.0},
                                        "invariants": {"divergence": {"value": 1e-3}, "heat_balance": {"value": 0.0}}}]})
    assert by(bad)["compose.invariants"] == "fail"
    assert by(_evidence(files=[("src/fluidcraft/cuda/heat3d.py", "M")]))["compose.isolation"] == "fail"
    assert by(_evidence(files=[("src/fluidcraft/cases/heat/cube_natural_convection_3d.py", "M")]))["compose.isolation"] == "fail"
    no_reg = _evidence()
    del no_reg["regress"]
    rows = vd.rows(no_reg, tab)
    assert vd.verdict(rows, tab["required"]) == "incomplete"
    cpu = {k: v for k, v in _evidence().items() if k not in ("lockstep", "recipe_check")}
    cpu["device_error"] = "no GPU"
    assert vd.verdict(vd.rows(cpu, tab), tab["required"]) == "incomplete"
    assert by(_evidence(regress=[{"what": "test x", "status": "fail (exit 1)"}]))["regress.affected"] == "fail"


def _swim_evidence(u, single=1e-15, self_max=1e-8):
    """A swimmer's lock-step evidence with the per-step velocity differences ``u`` (body at 1e-3 of them), four
    single steps at ``single`` and the reference's own difference from itself peaking at ``self_max``."""
    rows = [{"rel": {"u": v, "body": 1e-3 * v}, "iters": [8, 8], "ref_iters": [8, 8],
             "invariants": {"divergence": {"value": 1e-10}}} for v in u]
    singles = [{"seed": k, "rel": {"u": single, "body": single}, "iters": [8, 8], "ref_iters": [8, 8]} for k in range(4)]
    selves = [{"direction": d, "rows": [{"u": 1e-15}] * (len(u) - 1) + [{"u": self_max}]} for d in ("up", "down")]
    ls = {"steps": len(u), "kinds": {"u": "velocity", "body": "body"}, "rows": rows,
          "max_rel": {"u": max(u), "body": 1e-3 * max(u)}, "iterations_equal": True,
          "single_steps": singles, "self_sensitivity": selves}
    ev = _evidence(lockstep=ls)
    ev["manifest"] = {"problems": [], "modules": {"swim3d.Swim3D": []}, "invariants": ["divergence"]}
    return ev


def test_swimmer_flip_rule():
    """The swimmer rule of K4 (2026-11-12), with the reference's own round-off sensitivity."""
    tab = mf.table()
    lock = lambda ev: next(r for r in vd.rows(ev, tab) if r["name"] == "compose.lockstep")  # noqa: E731
    seen = [1e-15] * 8 + [1.2e-8, 5e-9, 2e-9, 9.5e-10, 1.2e-8, 6e-9, 7e-9, 4e-9, 1e-8, 7e-9, 5e-9, 4e-9]
    row = lock(_swim_evidence(seen))                      # a swimmer gate's differences, rounded
    assert row["verdict"] == "pass" and row["value"]["first_step_above_round_off"] == 9
    assert lock(_swim_evidence([1e-15] * 20))["verdict"] == "pass"                        # round-off throughout
    assert lock(_swim_evidence([1e-15, 1e-15, 3e-9] + [1e-9] * 17))["verdict"] == "fail"   # jump before step 5
    assert lock(_swim_evidence([1e-15] * 8 + [2e-5] * 12, self_max=1e-5))["verdict"] == "fail"  # above the bound
    assert lock(_swim_evidence(seen, single=1e-9))["verdict"] == "fail"                   # a single step off
    ev = _swim_evidence(seen)
    ev["lockstep"]["single_steps"][2]["rel"] = {"u": 2.8e-8, "body": 1e-11}              # one single step above round-off
    assert lock(ev)["verdict"] == "fail"                                                 # no self run: unexplained
    ev["lockstep"]["single_steps"][2]["self"] = [{"direction": "up", "rows": [{"u": 3e-8}]}]
    assert lock(ev)["verdict"] == "pass"                                                 # the reference moves too
    ev["lockstep"]["single_steps"][2]["self"] = [{"direction": "up", "rows": [{"u": 1e-12}]}]
    assert lock(ev)["verdict"] == "fail"
    assert lock(_swim_evidence(seen, self_max=1e-14))["verdict"] == "fail"                # reference not sensitive
    assert lock(_swim_evidence(seen, self_max=1e-10))["verdict"] == "fail"                # 120 times its own
    ev = _swim_evidence(seen)
    ev["lockstep"]["rows"][3]["iters"] = [9, 8]                                            # CG differs early
    assert lock(ev)["verdict"] == "fail"
    ev = _swim_evidence(seen)
    ev["lockstep"]["rows"][12]["iters"] = [9, 8]                                           # after the first jump
    assert lock(ev)["verdict"] == "pass"
    ev = _swim_evidence(seen)
    del ev["lockstep"]["self_sensitivity"]
    assert lock(ev)["verdict"] == "fail"
    flat = _evidence(lockstep={"max_rel": {"u": 1.2e-8, "T": 1e-13}})                     # no swimmer: per field
    assert lock(flat)["verdict"] == "fail"


def test_nudge_moves_nonzeros_by_one_ulp():
    st = {"u": (np.array([1.0, 0.0, -2.0]),), "q": np.array([0.5, 0.0])}
    up = lockstep.nudge(st)
    assert up["u"][0][1] == 0.0 and up["q"][1] == 0.0
    assert up["u"][0][0] == np.nextafter(1.0, 2.0) and up["q"][0] == np.nextafter(0.5, 1.0)
    down = lockstep.nudge(st, -np.inf)
    assert down["u"][0][2] == np.nextafter(-2.0, -3.0)


def test_affected_mapping():
    tab = mf.table()
    a = vd.affected({"step": "step3d.Flow3D", "modules": [{"cls": "heat3d.Heat3D"}]}, tab)
    assert "cube-natural-convection-3d" in a["catalogue"] and "tests/suite/test_cuda_heat3d_coupled.py" in a["tests"]
    from fluidcraft.harness import catalogue

    ids = {e["id"] for e in catalogue.cases()}
    for info in list(tab["modules"].values()) + list(tab["steps"].values()):
        assert set(info["catalogue"]) <= ids
        for t in info["tests"]:
            assert (ROOT / t).exists(), t


def test_cli_has_compose():
    from fluidcraft import cli

    with pytest.raises(SystemExit):
        cli.main(["compose", "--help"])


# ---- on a GPU with the CUDA layer ------------------------------------------------------------------------------

def _cuda():
    try:
        from fluidcraft.cuda import step3d

        return step3d.available() and hasattr(step3d.extension(), "Rigid")
    except Exception:
        return False


gpu = pytest.mark.skipif(not _cuda(), reason="the CUDA layer (_fluidcraft_step3d) is not available")


@gpu
@needs_cases
@pytest.mark.parametrize("path", [HEAT, TWO, TWO_CONTROLLED])
def test_compose_check_passes(path, capsys):
    from fluidcraft import cli

    assert cli.main(["compose", "check", str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "pass"


@gpu
@needs_cases
def test_compose_check_finds_the_missing_coupling(capsys):
    from fluidcraft import cli

    assert cli.main(["compose", "check", str(CASES / "compose-wrong-missing-coupling" / "compose.toml")]) == 1
    out = json.loads(capsys.readouterr().out)
    rec = {c["name"]: c for c in out["checks"]}["compose.recipe"]
    assert rec["verdict"] == "fail" and any("pre-stage" in p for p in rec["value"]["problems"])


def test_registry_gates_with_a_judge_context(tmp_path):
    """The gates of harness/gates/compose.py on a stand-in for the judge's context: the candidate's evidence comes back
    through ctx.python's stdout, the changed files from ctx.files, verdicts from the judge's table."""
    import subprocess
    from types import SimpleNamespace

    from fluidcraft.harness.gates import compose as gl2
    from fluidcraft.harness.compose import gate_registry

    ev = _evidence()
    ev.pop("files")
    ev["composition"] = {"step": "step3d.Flow3D", "modules": []}
    calls = []

    def python(code, timeout=None):
        calls.append(code)
        return subprocess.CompletedProcess([], 0, "noise\nL2-EVIDENCE " + json.dumps(ev) + "\n", "")

    files = [SimpleNamespace(path="cases/x/compose.toml", change="A"),
             SimpleNamespace(path="src/fluidcraft/ref/heat.py", change="M")]
    ctx = SimpleNamespace(root=tmp_path, judge_commit="abc", files=files, python=python,
                          touched=lambda g: ["cases/x/compose.toml"], seed=lambda label: 7)
    rows = {name: gl2._gate(name)(ctx) for name, _ in vd.GATES}
    assert len(calls) == 1                                  # one evidence run per manifest, shared by the gates
    assert rows["compose.lockstep"][0]["verdict"] == "pass" and rows["compose.lockstep"][0]["subject"] == "cases/x/compose.toml"
    assert rows["compose.isolation"][0]["verdict"] == "fail"  # the judge's file list, not the candidate's
    none = SimpleNamespace(touched=lambda g: [])
    assert gl2._gate("compose.recipe")(none)["verdict"] == "n/a"
    if not gate_registry.JUDGE_REGISTRY:
        assert gate_registry.check("x", 1, 2, "pass")["source"] == "judge"


def test_subject_block():
    from fluidcraft.harness.compose import evidence

    ev = {"composition": {"step": "step3d.Flow3D", "reference": "r", "modules": [{"cls": "heat3d.Heat3D",
                                                                                  "points": ["scalar *"]}]},
          "recipe": ["scalar 1: temperature/a"], "manifest_path": None}
    s = evidence.subject(ev)
    assert s["step"] == "step3d.Flow3D" and s["recipe_lines"] == 1 and len(s["recipe_sha256"]) == 64
