"""Usability of the agent tools found in an agent trial: waiting for a job, why a job waits or runs slowly,
where certify's ``out`` may write, and what the tool descriptions say.

* ``job_status`` and ``job_result`` take ``wait_seconds`` (0 by default: they answer at once, as before) and answer
  as soon as the job ends;
* a queued job says why (``queue``: the running jobs it waits for, the jobs ahead of it); a started job gives
  ``queued_seconds`` and the other jobs that ran at the same time (``sharing_with``);
* certify's ``out``: a bare file name goes into the job's folder, a path inside the repository's working tree is
  refused (a later ``gate`` on the working tree would fail on the file), a git-ignored path is kept;
* the descriptions say what a quick run is, that ``spec`` is a case.toml path, what ``gate`` without a candidate
  checks, and that the gate's judge is main by default.
"""

import subprocess
import time
from pathlib import Path

import pytest

from fluidcraft.agent import commands, tools
from fluidcraft.agent.jobs import JOB_FOLDER, Jobs

ROOT = Path(__file__).resolve().parents[2]
SLEEP = "import time, json, sys; time.sleep(float(sys.argv[1])); print(json.dumps({'slept': float(sys.argv[1])}))"


def sleeper(jobs: Jobs, seconds: float) -> str:
    return jobs.submit("score", ["-c", SLEEP, str(seconds)], {}, f"python -c sleep {seconds}")["id"]


@pytest.fixture
def box(tmp_path):
    return tools.Toolbox(root=ROOT, workdir=tmp_path / "jobs", level=1, max_running=2)


# ---- waiting ---------------------------------------------------------------------------------------------------

def test_job_status_answers_at_once_by_default_and_waits_for_the_end_when_asked(box):
    jid = sleeper(box.jobs, 2.0)
    assert box.job_status(jid)["status"] == "running"
    t0 = time.monotonic()
    st = box.job_status(jid, wait_seconds=120)
    assert st["status"] == "finished" and st["exit_code"] == 0
    assert time.monotonic() - t0 < 60                  # answered when the job ended, not after wait_seconds


def test_job_result_waits_then_carries_the_result(box):
    jid = sleeper(box.jobs, 1.0)
    res = box.job_result(jid, wait_seconds=120)
    assert res["status"] == "finished" and res["result"] == {"slept": 1.0}


def test_a_wait_shorter_than_the_job_returns_the_running_status(box):
    jid = sleeper(box.jobs, 5.0)
    t0 = time.monotonic()
    st = box.job_status(jid, wait_seconds=0.5)
    assert st["status"] == "running" and time.monotonic() - t0 < 4
    box.job_cancel(jid)


# ---- why a job waits, and what ran beside it -------------------------------------------------------------------

def test_a_queued_job_says_what_it_waits_for(tmp_path):
    jobs = Jobs(tmp_path / "jobs", ROOT, max_running=1)
    first = sleeper(jobs, 2.0)
    second = sleeper(jobs, 0.1)
    third = sleeper(jobs, 0.1)
    st = jobs.status(third)
    assert st["status"] == "queued"
    assert st["queue"]["waiting_for"] == [first] and st["queue"]["ahead"] == [second]
    assert st["queue"]["reason"] == "1 jobs of this server running, at most 1 at once"
    assert "queued_seconds" not in st and "sharing_with" not in st
    done = jobs.wait(third, 120)
    assert done["status"] == "finished" and "queue" not in done
    assert done["queued_seconds"] >= 1.0                 # it waited for the first job
    assert "sharing_with" not in done                   # one slot: nothing ran beside it


def test_jobs_that_run_at_the_same_time_name_each_other(tmp_path):
    jobs = Jobs(tmp_path / "jobs", ROOT, max_running=2)
    a, b = sleeper(jobs, 2.0), sleeper(jobs, 2.0)
    assert jobs.status(a)["sharing_with"] == [b] and jobs.status(b)["sharing_with"] == [a]
    jobs.wait(a, 120)
    jobs.wait(b, 120)
    c = sleeper(jobs, 0.1)
    st = jobs.wait(c, 120)
    assert st["queued_seconds"] < 1.0 and "sharing_with" not in st     # ran alone
    assert jobs.status(a)["sharing_with"] == [b]                          # still recorded after the end


# ---- certify's out -------------------------------------------------------------------------------------------

def _capture(box, monkeypatch):
    seen = []
    monkeypatch.setattr(commands, "has_flag", lambda cmd, flag: True)
    monkeypatch.setattr(box.jobs, "submit", lambda tool, argv, args, shown: seen.append(list(argv)) or {"id": "x"})
    monkeypatch.setattr(box.jobs, "wait", lambda *a, **k: None)
    monkeypatch.setattr(box.jobs, "output", lambda *a, **k: {})
    return seen


def _in_git():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"],
                              capture_output=True).returncode == 0
    except OSError:
        return False


def test_out_with_a_bare_name_goes_into_the_job_folder(box, monkeypatch):
    seen = _capture(box, monkeypatch)
    box.certify("taylor_green_abc.run", out="certificate.json")
    argv = seen[-1]
    assert argv[argv.index("--out") + 1] == f"{JOB_FOLDER}/certificate.json"


def test_the_job_folder_placeholder_becomes_the_folder(tmp_path):
    jobs = Jobs(tmp_path / "jobs", ROOT)
    code = "import sys, json; open(sys.argv[1], 'w').write('{}'); print(json.dumps({'ok': True}))"
    job = jobs.submit("certify", ["-c", code, f"{JOB_FOLDER}/certificate.json"], {},
                      f"python -c ... {JOB_FOLDER}/certificate.json")
    st = jobs.wait(job["id"], 120)
    assert st["status"] == "finished" and st["exit_code"] == 0
    assert (tmp_path / "jobs" / job["id"] / "certificate.json").is_file()
    assert JOB_FOLDER not in st["command"] and st["command"].endswith(f"{job['id']}/certificate.json")


@pytest.mark.skipif(not _in_git(), reason="the root is not a git working tree")
def test_out_inside_the_working_tree_is_refused_with_the_reason(box, monkeypatch):
    seen = _capture(box, monkeypatch)
    for out in ("cases/sphere-115/certificate-quick.json", "certificate-full.json/../x.json", "docs/c.json"):
        with pytest.raises(ValueError, match="result.json in the job's folder") as ex:
            box.certify("taylor_green_abc.run", out=out)
        assert "judge.paths" in str(ex.value) and "bare file name" in str(ex.value)
    assert seen == []                                     # nothing was started
    box.certify("taylor_green_abc.run", out="runs/fluidcraft-tools-test/certificate.json")     # ignored by git: kept
    argv = seen[-1]
    assert argv[argv.index("--out") + 1] == "runs/fluidcraft-tools-test/certificate.json"
    inside = Path(box.jobs.workdir) / "mine.json"           # the job folders: each job keeps its own files there
    with pytest.raises(ValueError, match="job folders"):
        box.certify("taylor_green_abc.run", out=str(inside))
    with pytest.raises(ValueError, match="outside"):
        box.certify("taylor_green_abc.run", out=str(ROOT.parent / "x.json"))


def test_out_names_that_are_not_file_names_are_refused(box, monkeypatch):
    _capture(box, monkeypatch)
    for bad in ("..", ".", "-rf"):
        with pytest.raises(ValueError):
            box.certify("taylor_green_abc.run", out=bad)


# ---- descriptions --------------------------------------------------------------------------------------------

def _doc(name):
    import inspect

    return inspect.getsource(getattr(tools.Toolbox, name))


def test_the_descriptions_say_what_the_trial_agents_missed():
    for name in ("job_status", "job_result"):
        assert "wait" in _doc(name)
    assert "queue" in _doc("job_status") and "sharing_with" in _doc("job_status")
    for name in ("score", "certify"):
        assert "health check" in _doc(name) and "case.toml" in _doc(name)
    out = _doc("certify")
    assert "job's folder" in out and "refused" in out
    gate = _doc("gate")
    assert "untracked" in gate and "judge.paths" in gate and "main" in gate
