"""Level 3 of the harness (``fluidcraft operator``): the slot table, the criteria freeze, the verdict rules of the
gate pipeline, and the order gate failing on a deliberately broken operator."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import shutil
import stat
import subprocess

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from fluidcraft.harness.operators import gates as op
from fluidcraft.harness.operators import measure as opmeasure
from fluidcraft.ref import ops  # noqa: E402

REPO = op.find_root(os.path.dirname(__file__))


def test_slot_table_names_the_pipeline_and_real_parameters():
    slots = op.load_slots()
    assert slots["pipeline"] == list(op.GATES)
    assert set(slots["slots"]) == {"convection", "immerse", "closure", "corrector", "precond"}
    for name, slot in slots["slots"].items():
        param = slot["reference"]["parameter"]
        for maker in slot["reference"]["makers"]:
            if " " in maker:                                   # described, not a plain function
                continue
            mod, fn = maker.rsplit(".", 1)
            sig = inspect.signature(getattr(importlib.import_module(mod), fn))
            assert param in sig.parameters or name == "precond", (name, maker)
    conv = slots["slots"]["convection"]
    for key in conv["reference"]["options"]:                 # the options on record exist
        assert key in ops.CONVECTION
    assert conv["criteria_template"]["order"]["operator"]["window"][0] >= op.FLOORS["order_low"]


def test_init_freezes_and_the_gate_refuses_changed_criteria(tmp_path):
    out = op.init(tmp_path, "demo-scheme", "convection", "quick")
    assert out["frozen"] and set(out["sha256"]) == set(op.CRITERIA_FILES)
    folder = tmp_path / "cases" / "demo-scheme"
    for f in op.CRITERIA_FILES:                                # read-only to the candidate
        assert not os.stat(folder / f).st_mode & stat.S_IWUSR
    with pytest.raises(FileExistsError):
        op.init(tmp_path, "demo-scheme", "convection", "quick")
    ctx = op.Context(tmp_path, "demo-scheme", 1)
    rows = {r["name"]: r for r in op.gate_criteria_frozen(ctx)}
    assert rows["criteria.frozen.hash"]["verdict"] == "pass"
    assert rows["criteria.frozen.history"]["verdict"] == "n/a"    # not a git checkout
    os.chmod(folder / "criteria.json", stat.S_IWUSR | stat.S_IRUSR)
    crit = json.loads((folder / "criteria.json").read_text(encoding="utf-8"))
    crit["order"]["operator"]["window"] = [0.5, 3.0]           # loosened after the freeze
    (folder / "criteria.json").write_text(json.dumps(crit), encoding="utf-8")
    ctx = op.Context(tmp_path, "demo-scheme", 1)
    rows = {r["name"]: r for r in op.gate_criteria_frozen(ctx)}
    assert rows["criteria.frozen.hash"]["verdict"] == "fail"


def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=gate-test", "-c", "user.email=gate-test", "-C", str(root), *args],
                   check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_history_check_needs_the_criteria_committed_alone_and_untouched(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "README").write_text("x\n")
    _git(tmp_path, "add", "README")
    _git(tmp_path, "commit", "-q", "-m", "start")
    op.init(tmp_path, "demo-scheme", "convection", "quick")
    _git(tmp_path, "add", "cases")
    _git(tmp_path, "commit", "-q", "-m", "criteria")
    rows = {r["name"]: r for r in op.gate_criteria_frozen(op.Context(tmp_path, "demo-scheme", 1))}
    assert rows["criteria.frozen.history"]["verdict"] == "pass", rows
    md = tmp_path / "cases" / "demo-scheme" / "criteria.md"
    os.chmod(md, stat.S_IWUSR | stat.S_IRUSR)
    md.write_text(md.read_text() + "\nchanged later\n")
    _git(tmp_path, "commit", "-q", "-am", "edit the criteria")
    rows = {r["name"]: r for r in op.gate_criteria_frozen(op.Context(tmp_path, "demo-scheme", 1))}
    assert rows["criteria.frozen.hash"]["verdict"] == "fail"
    assert rows["criteria.frozen.history"]["verdict"] == "fail"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_the_walkthrough_criteria_freeze_in_a_repository_of_their_own(tmp_path):
    # a lock binds the criteria to a commit of the repository where they were frozen, so the shipped criteria are
    # frozen here in a temporary repository, as a user's would be; a lock in this tree must hold the same hashes
    _git(tmp_path, "init", "-q")
    (tmp_path / "README").write_text("x\n")
    _git(tmp_path, "add", "README")
    _git(tmp_path, "commit", "-q", "-m", "start")
    folder = tmp_path / "cases" / "weno3"
    folder.mkdir(parents=True)
    for f in op.CRITERIA_FILES:
        shutil.copyfile(REPO / "cases" / "weno3" / f, folder / f)
    out = op.freeze(tmp_path, "weno3")
    _git(tmp_path, "add", "cases")
    _git(tmp_path, "commit", "-q", "-m", "criteria")
    rows = {r["name"]: r for r in op.gate_criteria_frozen(op.Context(tmp_path, "weno3", 1))}
    assert rows["criteria.frozen.hash"]["verdict"] == "pass", rows
    assert rows["criteria.frozen.history"]["verdict"] == "pass", rows
    shipped = REPO / "cases" / "weno3" / "criteria.lock.json"
    if shipped.exists():
        assert json.loads(shipped.read_text(encoding="utf-8"))["sha256"] == out["sha256"]


def test_verdict_rules():
    crit = {"device": {"paths": []}, "kernel": False}
    rows = [op.row("x", 1, 1, "pass", gate=g) for g in op.required(crit)]
    assert op.summarize(rows, crit)[1] == "pass"
    rows_na = [r if r["gate"] != "ref.order" else op.row("x", None, 1, "n/a", gate="ref.order") for r in rows]
    summary, verdict = op.summarize(rows_na, crit)
    assert verdict == "incomplete" and summary["required_missing"] == ["ref.order"]
    assert op.summarize(rows + [op.row("y", 0, 1, "fail", gate="perf.step", counts=True)], crit)[1] == "fail"
    assert "cuda.lockstep" in op.required({"device": {"paths": ["core3d"]}})
    a = {"commit": "a", "criteria_sha256": "s", "name": "n", "checks": []}
    with pytest.raises(ValueError):
        op.merge([a, {**a, "commit": "b"}])


def _broken_face(up, c, dn, eps):
    q0, q1 = 1.5 * c + 0.5 * up, 0.5 * (c + dn)                # sign typo: - 0.5 up
    b0, b1 = (c - up) ** 2, (dn - c) ** 2
    tau = jnp.abs(b0 - b1)
    a0, a1 = 0.25 * (1.0 + tau / (b0 + eps)), 0.75 * (1.0 + tau / (b1 + eps))
    return (a0 * q0 + a1 * q1) / (a0 + a1)


def test_order_gate_fails_a_broken_operator(tmp_path, monkeypatch):
    monkeypatch.setitem(ops.CONVECTION, "weno3_broken",
                        lambda u, h: ops.make_convection_upwind(lambda a, b, c: _broken_face(a, b, c, h * h))(u, h))
    op.init(tmp_path, "broken", "convection", "weno3_broken")
    ctx = op.Context(tmp_path, "broken", 5)
    orders = opmeasure.operator_order("weno3_broken", 2, range(4))["orders"]
    rows = op._order_rows("ref.order", "ref.order.operator.2d", orders, ctx.criteria["order"]["operator"], ctx.source)
    assert rows and all(r["verdict"] == "fail" for r in rows), rows


def test_command_line_prints_the_slots(capsys):
    from fluidcraft import cli

    assert cli.main(["operator", "slots"]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "fluidcraft-slots/1"
    with pytest.raises(SystemExit) as ex:                      # help of the subcommand itself
        cli.main(["operator", "--help"])
    assert ex.value.code == 0
    assert "gate" in capsys.readouterr().out


def test_full_size_regression_reads_only_the_named_run(tmp_path):
    op.init(tmp_path, "demo-scheme", "convection", "quick", draft=True)
    path = tmp_path / "cases" / "demo-scheme" / "criteria.json"
    crit = json.loads(path.read_text(encoding="utf-8"))
    crit["regression"] = {"quick": [], "full": [{"case": "cylinder_re100_2d.run", "path": "analysis.fixed.st", "range": [0.162, 0.167],
                                                "run": "python -m fluidcraft.cases.bodies.cylinder_re100_2d case=fixed,d=16 --convection quick"}]}
    path.write_text(json.dumps(crit), encoding="utf-8")
    op.freeze(tmp_path, "demo-scheme")
    reports = {}
    for label, spec, scheme, st in (("named", "case=fixed,d=16", "quick", 0.1664), ("other", "case=pm,d=16", "quick", 0.1664),
                                    ("scheme", "case=fixed,d=16", "central", 0.1664), ("miss", "case=fixed,d=16", "quick", 0.169)):
        f = tmp_path / f"{label}.json"
        f.write_text(json.dumps({"spec": spec, "convection_default": scheme, "analysis": {"fixed": {"st": st}}}))
        reports[label] = f
    verdicts = {}
    for label, f in reports.items():
        ctx = op.Context(tmp_path, "demo-scheme", 1, regress_reports={"cylinder_re100_2d.run": str(f)}, regress="full")
        (r,) = op.gate_regress_catalogue(ctx)
        verdicts[label] = r["verdict"]
    assert verdicts == {"named": "pass", "other": "fail", "scheme": "fail", "miss": "fail"}


# ---------------------------------------------------------------------------- signed revisions of frozen criteria

def _frozen_repo(tmp_path):
    """A repository with the demo criteria frozen and committed alone, and a local identity for commits."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "gate-test")
    _git(tmp_path, "config", "user.email", "gate-test")
    (tmp_path / "README").write_text("x\n")
    _git(tmp_path, "add", "README")
    _git(tmp_path, "commit", "-q", "-m", "start")
    op.init(tmp_path, "demo-scheme", "convection", "quick")
    _git(tmp_path, "add", "cases")
    _git(tmp_path, "commit", "-q", "-m", "criteria")
    return tmp_path / "cases" / "demo-scheme"


def _edit(path, change):
    os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
    if path.suffix == ".json":
        crit = json.loads(path.read_text(encoding="utf-8"))
        change(crit)
        path.write_text(json.dumps(crit, indent=1) + "\n", encoding="utf-8")
    else:
        path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")


def _frozen_rows(root):
    return {r["name"]: r for r in op.gate_criteria_frozen(op.Context(root, "demo-scheme", 1))}


def _widen(crit):
    crit["order"]["operator"]["window"] = [1.8, 2.2]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_editorial_revision_signed_by_the_lead_passes(tmp_path):
    folder = _frozen_repo(tmp_path)
    _edit(folder / "criteria.md", lambda t: t + "\nReworded.\n")
    _edit(folder / "criteria.json", lambda c: c.update(description="reworded"))
    rows = _frozen_rows(tmp_path)
    assert rows["criteria.frozen.hash"]["verdict"] == "fail"           # changed and not yet re-frozen
    out = op.refreeze(tmp_path, "demo-scheme", "editorial redaction", "lead")
    assert out["committed"] and out["revision"] == 1 and out["normative_changes"] == []
    rows = _frozen_rows(tmp_path)
    for name in ("criteria.frozen.hash", "criteria.frozen.chain", "criteria.frozen.history"):
        assert rows[name]["verdict"] == "pass", rows[name]
    with pytest.raises(ValueError):
        op.refreeze(tmp_path, "demo-scheme", "again", "lead")       # nothing changed since revision 1
    with pytest.raises(ValueError):
        op.refreeze(tmp_path, "demo-scheme", "x", "someone")        # a role, never a person


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_threshold_change_signed_by_the_lead_fails(tmp_path):
    folder = _frozen_repo(tmp_path)
    _edit(folder / "criteria.json", _widen)
    with pytest.raises(ValueError, match="order.operator.window"):
        op.refreeze(tmp_path, "demo-scheme", "wider window", "lead")
    # a lock forged by hand, signed with the role lead, fails the chain check of the gate
    lock_path = folder / "criteria.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    now = {f: op.file_sha256(folder / f) for f in op.CRITERIA_FILES}
    lock["revisions"].append({"revision": 1, "sha256": now, "previous_sha256": lock["sha256"], "signer": "lead",
                              "reason": "wider window", "normative_changes": []})
    lock["sha256"] = now
    lock_path.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
    _git(tmp_path, "add", "cases")
    _git(tmp_path, "commit", "-q", "-m", "forged revision")
    rows = _frozen_rows(tmp_path)
    assert rows["criteria.frozen.hash"]["verdict"] == "pass"
    assert rows["criteria.frozen.chain"]["verdict"] == "fail", rows["criteria.frozen.chain"]
    assert "order.operator.window" in rows["criteria.frozen.chain"]["note"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_threshold_change_signed_by_the_owner_passes(tmp_path):
    folder = _frozen_repo(tmp_path)
    _edit(folder / "criteria.json", _widen)
    out = op.refreeze(tmp_path, "demo-scheme", "wider window", "owner")
    assert out["normative_changes"] == ["order.operator.window[0]", "order.operator.window[1]"]
    rows = _frozen_rows(tmp_path)
    for name in ("criteria.frozen.hash", "criteria.frozen.chain", "criteria.frozen.history"):
        assert rows[name]["verdict"] == "pass", rows[name]
    # a later edit without a revision fails again, measured from the latest revision's commit
    _edit(folder / "criteria.md", lambda t: t + "\nlater\n")
    _git(tmp_path, "commit", "-q", "-am", "edit after the revision")
    rows = _frozen_rows(tmp_path)
    assert rows["criteria.frozen.hash"]["verdict"] == "fail"
    assert rows["criteria.frozen.history"]["verdict"] == "fail"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_revision_over_an_unsigned_re_freeze_of_the_first_lock_format(tmp_path):
    """A lock of the first format re-frozen by hand (hashes replaced, the old ones under "previous"): the first
    freeze stays revision 0, and a signed revision makes the chain whole again."""
    folder = _frozen_repo(tmp_path)
    lock_path = folder / "criteria.lock.json"
    first = json.loads(lock_path.read_text(encoding="utf-8"))
    legacy = {"schema": "fluidcraft-operator-lock/1", "name": "demo-scheme", "sha256": first["sha256"]}
    lock_path.write_text(json.dumps(legacy, indent=1) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-q", "-am", "first lock format")
    _edit(folder / "criteria.json", lambda c: c["option_off"].update(baseline_source="the base commit"))
    now = {f: op.file_sha256(folder / f) for f in op.CRITERIA_FILES}
    lock_path.write_text(json.dumps({**legacy, "sha256": now, "previous": {"sha256": first["sha256"]}}, indent=1)
                         + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-q", "-am", "unsigned re-freeze")
    assert _frozen_rows(tmp_path)["criteria.frozen.hash"]["verdict"] == "fail"
    op.refreeze(tmp_path, "demo-scheme", "editorial redaction", "lead")
    rows = _frozen_rows(tmp_path)
    for name in ("criteria.frozen.hash", "criteria.frozen.chain", "criteria.frozen.history"):
        assert rows[name]["verdict"] == "pass", rows[name]
