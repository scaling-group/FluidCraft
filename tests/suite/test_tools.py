"""The agent's tools (fluidcraft.agent.tools), called as ``fluidcraft call`` calls them: through
:func:`fluidcraft.agent.call.invoke`, which checks every argument against the tool's signature."""

import inspect
from pathlib import Path

import pytest

from fluidcraft import core
from fluidcraft.agent import commands, tools
from fluidcraft.agent.call import invoke
from fluidcraft.harness import catalogue

ROOT = Path(__file__).resolve().parents[2]


def call(box, name, args=None):
    return invoke(box, name, args or {})


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    work = tmp_path_factory.mktemp("tools")
    return tools.Toolbox(root=ROOT, workdir=work / "jobs", level=3)


def test_every_tool_is_listed_with_its_level_and_a_description():
    listed = {t["name"]: t for t in tools.describe(3)}
    assert set(listed) == set(tools.TOOL_LEVELS)
    for name, t in listed.items():
        assert t["level"] == tools.TOOL_LEVELS[name] and t["about"], name


def test_a_cap_decides_the_tools(tmp_path):
    for level in range(4):
        b = tools.Toolbox(root=ROOT, workdir=tmp_path / f"jobs{level}", level=level)
        assert set(b.tools()) == {n for n, lvl in tools.TOOL_LEVELS.items() if lvl <= level}
    b = tools.Toolbox(root=ROOT, workdir=tmp_path / "jobs1", level=1)
    with pytest.raises(ValueError, match="scope is spec"):
        b.gate(scope="compose")


def test_lookups(box):
    out = call(box, "list_cases", {"status": "validated"})
    assert out["count"] > 0 and all(c["status"] == "validated" for c in out["cases"])
    for name in core.CATALOGUE_BLOCKS:          # each further core lists the entries of its catalogue blocks
        of = call(box, "list_cases", {"core": name})
        assert {c["id"] for c in of["cases"]} == {e["id"] for e in catalogue.cases() if name in e.get("cores", {})}
    allc = call(box, "list_cases", {"bench": True, "text": "cylinder"})
    assert "taylor_green_abc.run" in allc["bench_cases"]
    info = call(box, "case_info", {"case": "taylor-green-abc"})
    assert info["case"] == "taylor_green_abc.run" and info["catalogue"]["status"] == "code-verification"
    assert info["cores"][0] == "projection" and set(info["cores"]) <= set(core.NAMES)
    cores = call(box, "list_cores")
    assert cores["default"] == "projection" and [c["name"] for c in cores["cores"]] == list(core.NAMES)
    adv = call(box, "advise", {"description": "2D cylinder oscillating in fluid at rest, Re 35, KC 1"})
    assert adv["matches"][0]["id"] == "oscillating-cylinder-2d"
    adv = call(box, "advise", {"spec": {"geometry": "sphere", "dim": 3, "Re": 300, "body": "fixed"}, "top": 2})
    assert len(adv["matches"]) == 2 and adv["matches"][0]["id"].startswith("sphere")


def test_score_certify_and_read_certificate(box):
    rep = call(box, "score", {"case": "taylor_green_abc.run", "quick": True, "wait_seconds": 600})
    assert rep["status"] == "finished" and rep["exit_code"] == 0
    assert rep["result"]["passed"] is True and rep["command"] == "fluidcraft score taylor_green_abc.run --quick"
    cert = call(box, "certify", {"case": "taylor-green-abc", "quick": True, "wait_seconds": 600})
    assert cert["status"] == "finished" and cert["exit_code"] == 0
    assert cert["result"]["certificate"].startswith("fluidcraft-certificate/") and cert["result"]["verdict"] == "pass"
    digest = call(box, "read_certificate", {"source": cert["job_id"]})["digest"]
    assert digest["verdict"] == "pass" and digest["failed"] == []
    # a stored certificate file, read back by path
    path = Path(box.jobs.workdir) / cert["job_id"] / "result.json"
    again = call(box, "read_certificate", {"source": str(path)})
    assert again["certificate"] == cert["result"] and again["digest"]["schema"] == cert["result"]["certificate"]


def test_long_run_returns_a_handle_then_finishes(box):
    out = call(box, "certify", {"case": "taylor_green_abc.run", "quick": True, "wait_seconds": 0})
    assert out["status"] in ("queued", "running") and out["result"] is None
    jid = out["job_id"]
    assert any(j["job_id"] == jid for j in call(box, "list_jobs")["jobs"])
    st = box.jobs.wait(jid, 600)
    assert st["status"] == "finished"
    res = call(box, "job_result", {"job_id": jid})
    assert res["result"]["verdict"] == "pass"


def test_cancel(box):
    out = call(box, "score", {"case": "taylor_green_abc.run", "quick": False, "wait_seconds": 0})
    st = call(box, "job_cancel", {"job_id": out["job_id"]})
    assert st["status"] == "cancelled"
    assert call(box, "job_status", {"job_id": out["job_id"]})["status"] == "cancelled"


def test_a_run_outlives_its_session_and_is_read_by_the_next(tmp_path):
    from fluidcraft.agent.jobs import Jobs

    first = Jobs(tmp_path / "jobs", ROOT)
    code = "import time, json; time.sleep(3); print(json.dumps({'done': True}))"
    job = first.submit("score", ["-c", code], {}, "python -c ...")
    assert first.status(job["id"])["status"] == "running"
    second = Jobs(tmp_path / "jobs", ROOT)          # a new session process on the same folder
    assert second.status(job["id"])["status"] == "detached"
    st = second.wait(job["id"], 60)
    assert st["status"] == "finished" and st["exit_code"] == 0
    assert second.output(job["id"])["result"] == {"done": True}
    first.wait(job["id"], 60)


def test_envs_reference_backend_on_the_smoke_grid(box):
    out = call(box, "envs", {"n": 3, "re": [80.0, 100.0, 120.0], "calls": 2, "control_steps": 2,
                             "wait_seconds": 600})
    assert out["status"] == "finished", out
    r = out["result"]
    assert r["n"] == 3 and r["steps"] == 4 and r["finite"] is True
    assert [e["re"] for e in r["environments"]] == [80.0, 100.0, 120.0]
    assert r["check"]["verdict"] == "pass", r["check"]


def test_gradient_with_central_differences(box):
    out = call(box, "gradient", {"nsteps": 2, "wait_seconds": 600})
    assert out["status"] == "finished", out
    r = out["result"]
    assert set(r["gradient"]) == {"inflow", "radius", "heave", "rotation"}
    assert r["check"]["verdict"] == "pass", r["check"]


def test_gate_tools_report_what_this_build_has(box):
    """A missing command answers "not available in this build"; a present one runs through the job machinery: the
    read-only ones (envelope, cost_quote, operator_slots) to a JSON result, the long ones (geometry,
    compose, operator) started without waiting and cancelled (their own tests cover what they compute)."""
    quick = {"envelope": {"case": "taylor-green-abc"}, "cost_quote": {"case": "taylor-green-abc"}, "operator_slots": {}}
    started = {"geometry_check": {"spec": "pyproject.toml", "wait_seconds": 0},
               "compose_check": {"composition": "pyproject.toml", "wait_seconds": 0},
               "compose_gate": {"composition": "pyproject.toml", "wait_seconds": 0},
               "operator_gate": {"name": "no-such-change", "wait_seconds": 0}}
    # gate makes a checkout of the judge in the repository: not started from a test (its own tests run it)
    absent = {"gate": {"scope": "spec"}, "case_new": {"anchor": "taylor-green-abc", "name": "demo"},
              "operator_init": {"name": "demo", "slot": "convection", "option": "x"},
              "operator_freeze": {"name": "demo"}}
    for name, args in {**quick, **started, **absent}.items():
        if name in absent and commands.has(name):
            continue
        if not commands.has(name):
            out = call(box, name, args)
            assert out["available"] is False and "not available in this build" in out["message"], name
        elif name in quick:
            out = call(box, name, args)
            assert out["available"] is True and out["status"] == "finished", (name, out)
            assert isinstance(out["result"], dict), (name, out)
        elif name in started:
            out = call(box, name, args)
            assert out["available"] is True and out["job_id"], (name, out)
            call(box, "job_cancel", {"job_id": out["job_id"]})


def test_compose_and_operator_gate_arguments(box, monkeypatch):
    """The command line each judge and regress argument becomes."""
    seen = []
    monkeypatch.setattr(commands, "has", lambda tool: True)
    monkeypatch.setattr(box, "_stage", lambda tool, words, args, wait: seen.append(words) or {})
    box.compose_gate("pyproject.toml")
    box.compose_gate("pyproject.toml", steps=20, seed=3, judge="main", regress=True)
    box.operator_gate("weno3")
    box.operator_gate("weno3", gates=["ref.order"], regress="quick")
    assert seen == [["compose", "gate", "pyproject.toml"],
                    ["compose", "gate", "pyproject.toml", "--steps", "20", "--seed", "3", "--judge-commit", "main",
                     "--regress"],
                    ["operator", "gate", "weno3"],
                    ["operator", "gate", "weno3", "--stages", "ref.order", "--regress", "quick"]]


def test_paths_stay_inside_the_root(box):
    with pytest.raises(ValueError, match="outside"):
        box.read_certificate(str(Path(ROOT).parent / "x.json"))


def test_every_command_of_the_toolbox_is_this_python_running_fluidcraft(box, monkeypatch):
    # the toolbox starts no other program (no scheduler, no remote shell): every job is the running interpreter
    # with a module of this package, started by the job runner
    seen = []
    monkeypatch.setattr(commands, "has", lambda tool: True)
    monkeypatch.setattr(box.jobs, "submit", lambda tool, argv, args, shown: seen.append(list(argv)) or {"id": "x"})
    monkeypatch.setattr(box.jobs, "wait", lambda *a, **k: None)
    monkeypatch.setattr(box.jobs, "output", lambda *a, **k: {})
    box.score("taylor_green_abc.run")
    box.certify("taylor_green_abc.run")
    box.envs()
    box.gradient()
    box.gate("spec")
    box.compose_gate("pyproject.toml")
    box.operator_gate("weno3")
    assert len(seen) == 7
    assert all(a[:2] in (tools.CLI, tools.WORKER) for a in seen), seen
    from fluidcraft.agent import jobs

    assert "[sys.executable] + list(argv)" in inspect.getsource(jobs.Jobs.submit)
    assert '[sys.executable, "-m", "fluidcraft.agent.jobs"' in inspect.getsource(jobs.Jobs)
