"""Job handles for long runs: every run is a local subprocess with its own folder.

A job is one command (``python -m fluidcraft.cli ...`` or ``python -m fluidcraft.agent.worker ...``) started
from the server's root folder, with its standard output and error in files of the job folder
(``<workdir>/<job id>/``) and its record in ``job.json``. A tool that starts a job waits up to its
``wait_seconds`` and then returns the job's status; ``job_status`` / ``job_result`` / ``job_cancel`` read or stop it
later. At most ``max_running`` jobs run at once; the rest wait in the queue (status ``queued``).

Each command runs under a small wrapper (``python -m fluidcraft.agent.jobs <folder> -- <command>``) in a session of
its own: the wrapper writes the command's process id to ``pid.json`` and its exit code to ``exit.json``, so a run
outlives the server that started it, and a later server process reads its end from the folder.

Statuses: ``queued``, ``running``, ``finished`` (the process ended; ``exit_code`` says how: for ``certify`` 0 is
pass, 1 fail, 3 unavailable, 4 incomplete), ``cancelled``, ``detached`` (started by an earlier server process, not
ended yet; its result is read when ``exit.json`` appears), ``lost`` (queued when an earlier server process
stopped and never started, or stopped without recording its end). Every run is a local process.

A queued job's status says why it waits (``queue``: the running jobs that hold the slots, the queued jobs ahead
of it); a started job's status gives ``queued_seconds`` and, when other jobs of this server ran at the same time
(sharing the machine's GPU and CPU), their ids in ``sharing_with``. ``seconds`` counts from the start of the run.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

RESULT_MAX_CHARS = 200_000          # a larger result is left in its file and summarised
FRAME_TOOLS = ("look", "refine", "certify", "score", "compose_gate", "gate")   # runs that write frames (fluidcraft.frames)


STATE_TOOLS = ("look", "refine")      # runs whose final state the next stage starts from (fluidcraft.restart)


def _frames_available() -> bool:
    """A build with live frames (``fluidcraft.frames``, which declares ``FLUIDCRAFT_FRAMES`` as its variable)."""
    import importlib.util

    try:
        return importlib.util.find_spec("fluidcraft.frames") is not None
    except (ImportError, ValueError):
        return False
JOB_FOLDER = "{job_folder}"         # in a submitted command: the job's own folder


def parse_json_output(text: str):
    """The JSON object a command printed: the whole output, else the last object that starts a line and runs to
    the end of the output (log lines before it are skipped); ``None`` when there is none."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    starts = [m.start() for m in re.finditer(r"(?m)^[\{\[]", text)]
    for s in reversed(starts):
        try:
            obj, end = decoder.raw_decode(text, s)
        except ValueError:
            continue
        if not text[end:].strip():
            return obj
    return None


class Jobs:
    """The jobs of one server (see the module text)."""

    def __init__(self, workdir: Path, root: Path, max_running: int = 2):
        self.workdir = Path(workdir).resolve()
        self.root = Path(root).resolve()
        self.max_running = max(1, int(max_running))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._jobs: dict[str, dict] = {}
        self._load()

    # ------------------------------------------------------------------ records

    def _load(self):
        """Read the records of earlier server processes: a job that ran on records its end in ``exit.json``."""
        for rec in sorted(self.workdir.glob("job-*/job.json")):
            try:
                job = json.loads(rec.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if job.get("status") == "queued":
                job["status"] = "lost"
                job["note"] = "queued when an earlier server process stopped; never started"
                self._write(job)
            elif job.get("status") in ("running", "detached"):
                job["status"] = "detached"
                job["note"] = "started by an earlier server process; its result is read when it ends"
            self._jobs[job["id"]] = job
            self._settle(job)

    def _settle(self, job: dict) -> None:
        """A job no process of this server watches: finished once its wrapper has written ``exit.json``."""
        if job.get("status") != "detached":
            return
        try:
            end = json.loads((self._dir(job) / "exit.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if job.get("wrapper_pid") and not _alive(job["wrapper_pid"]):
                job["status"] = "lost"
                job["note"] = ("the run stopped without recording its end (stopped together with the server that "
                               "started it)")
                self._write(job)
            return
        job.update(status="cancelled" if end.get("cancelled") else "finished", exit_code=end.get("exit_code"),
                   ended=end.get("ended"))
        job.pop("note", None)
        self._write(job)

    def _next_id(self, tool: str) -> str:
        numbers = [int(m.group(1)) for j in self._jobs for m in [re.match(r"job-(\d+)", j)] if m]
        return f"job-{max(numbers, default=0) + 1:04d}-{tool}"

    def _dir(self, job: dict) -> Path:
        return self.workdir / job["id"]

    def _write(self, job: dict):
        d = self._dir(job)
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")

    def _shown_dir(self, job: dict) -> str:
        d = self._dir(job)
        try:
            return d.relative_to(self.root).as_posix()
        except ValueError:
            return d.as_posix()

    # ------------------------------------------------------------------ life cycle

    def submit(self, tool: str, argv: list[str], args: dict, shown: str) -> dict:
        """Queue ``python <argv>`` (``shown`` is the command as a user would type it) and start it when a slot
        is free. :data:`JOB_FOLDER` in an argument or in ``shown`` stands for the job's own folder."""
        with self._lock:
            jid = self._next_id(tool)
            folder = self._dir({"id": jid})
            argv = [a.replace(JOB_FOLDER, str(folder)) for a in argv]
            shown = shown.replace(JOB_FOLDER, self._shown_dir({"id": jid}))
            job = {"id": jid, "tool": tool, "args": args, "command": shown,
                   "argv": [os.path.basename(sys.executable)] + list(argv), "status": "queued",
                   "exit_code": None, "created": time.time(), "started": None, "ended": None}
            self._jobs[job["id"]] = job
            self._expected(job)
            self._write(job)
            try:
                from . import status_page

                status_page.write_job(folder)
                status_page.write_index(self.workdir)
            except Exception:  # noqa: BLE001  (a page never stops a job)
                pass
            self._argv = getattr(self, "_argv", {})
            self._argv[job["id"]] = [sys.executable] + list(argv)
            self._pump()
            return job

    def _pump(self):
        """Note ended processes, then start queued jobs while slots are free."""
        with self._lock:
            for jid, proc in list(self._procs.items()):
                code = proc.poll()
                if code is None:
                    continue
                job = self._jobs[jid]
                if job["status"] == "running":
                    job["status"] = "finished"
                job["exit_code"] = code
                job["ended"] = time.time()
                self._write(job)
                del self._procs[jid]
            running = len(self._procs)
            for job in sorted(self._jobs.values(), key=lambda j: j["created"]):
                if running >= self.max_running:
                    break
                if job["status"] != "queued" or job["id"] not in getattr(self, "_argv", {}):
                    continue
                d = self._dir(job)
                env = dict(os.environ)
                env.setdefault("PYTHONUNBUFFERED", "1")
                if job["tool"] in FRAME_TOOLS and _frames_available():   # the solver's snapshots, in the job folder
                    env["FLUIDCRAFT_FRAMES"] = str(d / "frames")
                if job["tool"] in STATE_TOOLS:          # the stages of the ladder save their final state here
                    env["FLUIDCRAFT_STATE_OUT"] = str(d / "state.npz")
                wrapped = [sys.executable, "-m", "fluidcraft.agent.jobs", str(d), "--"] + self._argv.pop(job["id"])
                self._procs[job["id"]] = _launch(wrapped, self.root, env)
                job["wrapper_pid"] = self._procs[job["id"]].pid
                job["status"] = "running"
                job["started"] = time.time()
                self._write(job)
                running += 1

    def wait(self, job_id: str, seconds: float) -> dict:
        """Wait until the job ends or ``seconds`` pass; its status."""
        end = time.monotonic() + max(0.0, float(seconds))
        while True:
            st = self.status(job_id)
            if st["status"] not in ("queued", "running", "detached") or time.monotonic() >= end:
                return st
            time.sleep(min(0.25, max(0.0, end - time.monotonic())))

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            job = self._get(job_id)
            if job["status"] == "queued":
                getattr(self, "_argv", {}).pop(job_id, None)
                job["status"] = "cancelled"
                job["ended"] = time.time()
                self._write(job)
            elif job["status"] in ("running", "detached"):
                (self._dir(job) / "cancel").write_text("", encoding="utf-8")
                _stop(self._dir(job))
                proc = self._procs.pop(job_id, None)
                if proc is not None:
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    job["exit_code"] = proc.returncode
                job["status"] = "cancelled"
                job["ended"] = time.time()
                job.pop("note", None)
                self._write(job)
            self._pump()
            return self._public(job)

    # ------------------------------------------------------------------ reading

    def _get(self, job_id: str) -> dict:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job {job_id}; list_jobs prints the jobs of this server")
        return self._jobs[job_id]

    def _public(self, job: dict) -> dict:
        now = time.time()
        start = job.get("started")
        seconds = None if start is None else round((job.get("ended") or now) - start, 1)
        out = {"job_id": job["id"], "tool": job["tool"], "status": job["status"], "exit_code": job["exit_code"],
               "command": job["command"], "seconds": seconds, "folder": self._shown_dir(job),
               **({"note": job["note"]} if job.get("note") else {})}
        if job["status"] == "queued":
            out["queue"] = self._queue(job)
        if start is not None:
            out["queued_seconds"] = round(max(0.0, start - job["created"]), 1)
            beside = self._beside(job, now)
            if beside:
                out["sharing_with"] = beside
        out["status_page"] = f"{self._shown_dir(job)}/status.html"
        page = getattr(self, "run_page_url", None)       # the run page of the session
        if page:
            out["run_page"] = page
            base, _, token = page.partition("/?token=")
            out["status_url"] = f"{base}/{job['id']}/status.html?token={token}"
        exp = self._expected(job)
        if exp:
            out["expected"] = exp
            if job["status"] in ("running", "detached") and seconds is not None:
                lo, hi = exp["range_s"]
                out["eta_s"] = round(max(0.0, exp["estimate_s"] - seconds), 1)
                if seconds > hi:
                    out["over_estimate"] = (f"running {seconds / 60:.1f} min, past the upper estimate of "
                                            f"{hi / 60:.1f} min ({exp['basis']}); report this to the user before "
                                            f"starting other runs")
            prog = self._progress(job)
            if prog:
                out["progress"] = prog
                if "eta_s" in out and prog.get("fraction"):
                    # the share of the run (or of the suite) done gives the time left, as the status page shows it
                    from .status_page import job_state

                    try:
                        eta = job_state(self._dir(job), now)["eta_s"]
                    except (OSError, ValueError, KeyError, TypeError):
                        eta = None
                    if eta is not None:
                        out["eta_s"] = round(max(0.0, eta), 1)
        if job["status"] == "finished" and seconds is not None and not job.get("history_recorded"):
            self._record(job, seconds)
        return out

    # ------------------------------------------------------------------ expected durations (fluidcraft plan)

    def _stage(self, job: dict):
        from ..harness import plan

        words = [str(w) for w in job.get("argv", [])]
        return plan.stage_of(job["tool"], words)

    def _case(self, job: dict):
        words = [str(w) for w in job.get("argv", [])]
        try:
            if "--spec" in words:
                from ..harness import spec as spec_mod

                path = Path(words[words.index("--spec") + 1])
                return spec_mod.load(path if path.is_absolute() else self.root / path).bench
            if job["tool"] in ("certify", "score"):
                from ..harness import catalogue

                for w in words:
                    for e in catalogue.cases():
                        if w in (e["id"], e.get("bench_case")):
                            return e.get("bench_case")
        except Exception:      # an estimate is a convenience: a spec that does not load gives none
            return None
        return None

    def _expected(self, job: dict):
        """The expected duration of the job's stage (``fluidcraft plan``'s estimate from this machine's stage
        history or the recorded table), cached in the job's record."""
        if "expected" in job:
            return job["expected"]
        exp = None
        try:
            from ..harness import plan

            stage = self._stage(job)
            words = [str(w) for w in job.get("argv", [])]
            est = None
            if job["tool"] == "certify" and "--spec" in words and "--report" not in words:
                # a certificate of a case.toml: its mode from the command or the file, its price from the cost model
                from ..harness import spec as spec_mod

                path = Path(words[words.index("--spec") + 1])
                cs = spec_mod.load(path if path.is_absolute() else self.root / path)
                quick = "--quick" in words or bool(cs.quick)
                stage = "certify_quick" if quick else "certify_full"
                if not quick or cs.knobs.get("d") is not None:
                    runs, _ = plan.runs_of(cs, quick)
                    est = plan.model_estimate(cs.bench, runs) if runs else None
            if est is None and stage and stage != "certify_full":
                est = plan.estimate(stage, self._case(job), plan.history(self.workdir))
            if est and job["tool"] == "operator_gate" and "--run-suite" in words:
                # the full suite runs inside this gate: its estimate on the GPUs present is added
                from ..harness.operators import suite as suite_mod

                se = plan.suite_estimate(plan.history(self.workdir), len(suite_mod.gpu_ids()) or 1)
                if se:
                    est = {"estimate_s": round(est["estimate_s"] + se["estimate_s"], 1),
                           "range_s": [round(a + b, 1) for a, b in zip(est["range_s"], se["range_s"])],
                           "basis": f"{est['basis']}; full suite: {se['basis']}"}
            if est:
                exp = {"stage": stage, "estimate_s": est["estimate_s"], "range_s": est["range_s"],
                       "basis": est["basis"]}
        except Exception:
            exp = None
        job["expected"] = exp
        return exp

    def _progress(self, job: dict):
        """Where a running job is, from the lines it prints: the gates started (``gate: gate <name>``) and the
        last step counter of the form ``step k/N`` or ``k of N``."""
        err = self._dir(job) / "stderr.txt"
        try:
            with open(err, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 20000))
                tail = f.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        from .status_page import progress_of

        return progress_of(tail) or None

    def _record(self, job: dict, seconds: float) -> None:
        """Add a finished job to the stage history of this machine (once)."""
        from ..harness import plan

        result = None
        try:
            text = (self._dir(job) / "stdout.txt").read_text(encoding="utf-8", errors="replace")
            result = parse_json_output(text) if job["tool"] == "certify" else None
        except OSError:
            pass
        summ = None
        try:
            summ = json.loads((self._dir(job) / "suite" / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summ = None
        suite_ok = True
        if isinstance(summ, dict):
            # the suite's own time is a sample when it ran to its end (failed tests or not); the gate's other
            # stages are the rest, and only when the suite's time is known
            suite_ok = plan.record_suite(self.workdir, summ, job["exit_code"]) is not None
            seconds = seconds - float(summ.get("seconds") or 0.0)
        if job["exit_code"] == 0 and suite_ok:          # a failed or stopped run says nothing about the stage's time
            plan.record(self.workdir, job["tool"], [str(w) for w in job.get("argv", [])], seconds,
                        job["exit_code"], result)
        job["history_recorded"] = True
        self._write(job)

    def _queue(self, job: dict) -> dict:
        """Why a queued job waits: the runs that hold the slots and the queued jobs ahead of it."""
        running = sorted(self._procs)
        ahead = [j["id"] for j in sorted(self._jobs.values(), key=lambda j: j["created"])
                 if j["status"] == "queued" and j["created"] < job["created"] and j["id"] != job["id"]]
        return {"reason": f"{len(running)} jobs of this server running, at most {self.max_running} at once",
                "waiting_for": running, "ahead": ahead}

    def _beside(self, job: dict, now: float) -> list[str]:
        """Other jobs of this server whose run overlapped this job's run (so far): they share the machine's GPU
        and CPU with it."""
        start, end = job["started"], job.get("ended") or now
        out = []
        for other in sorted(self._jobs.values(), key=lambda j: j["created"]):
            s = other.get("started")
            if other["id"] == job["id"] or s is None:
                continue
            e = other.get("ended") or (now if other["status"] in ("running", "detached") else s)
            if s < end and start < e:
                out.append(other["id"])
        return out

    def status(self, job_id: str) -> dict:
        with self._lock:
            self._pump()
            self._settle(self._get(job_id))
            return self._public(self._get(job_id))

    def list(self) -> list[dict]:
        with self._lock:
            self._pump()
            for j in self._jobs.values():
                self._settle(j)
            return [self._public(j) for j in sorted(self._jobs.values(), key=lambda j: j["created"])]

    def output(self, job_id: str, tail_lines: int = 40) -> dict:
        """Status, the parsed JSON result (when the job printed one) and the last lines of its error output."""
        st = self.status(job_id)
        d = self._dir(self._get(job_id))
        out = {**st}
        stdout = (d / "stdout.txt").read_text(encoding="utf-8", errors="replace") if (d / "stdout.txt").exists() else ""
        stderr = (d / "stderr.txt").read_text(encoding="utf-8", errors="replace") if (d / "stderr.txt").exists() else ""
        if st["status"] in ("queued", "running", "detached"):
            out["result"] = None
        else:
            result = parse_json_output(stdout)
            if result is not None:
                (d / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
                text = json.dumps(result)
                if len(text) > RESULT_MAX_CHARS:
                    keys = list(result) if isinstance(result, dict) else None
                    out["result"] = None
                    out["result_file"] = f"{self._shown_dir(self._get(job_id))}/result.json"
                    out["note"] = (f"result of {len(text):,} characters left in result_file"
                                   + (f"; top-level keys: {', '.join(keys)}" if keys else ""))
                else:
                    out["result"] = result
            else:
                out["result"] = None
                out["stdout_tail"] = stdout.splitlines()[-tail_lines:]
        rep = d / "report.json"            # a certify run keeps the case's report (its results) beside the certificate
        if st["status"] not in ("queued", "running", "detached") and rep.exists():
            out["report_file"] = f"{self._shown_dir(self._get(job_id))}/report.json"
            try:
                out["report_summary"] = report_summary(json.loads(rep.read_text(encoding="utf-8", errors="replace")))
            except ValueError:
                out["report_summary"] = None
        if tail_lines > 0 and stderr.strip():
            out["stderr_tail"] = stderr.splitlines()[-tail_lines:]
        return out


REPORT_SUMMARY_CHARS = 20_000       # what a job's answer carries of a case's report (the whole stays in its file)


def report_summary(report, limit: int = REPORT_SUMMARY_CHARS):
    """The results of a case's report in a size an agent can read: every number, string and flag, with long lists
    (histories, fields) replaced by their length and their last value, and the deepest levels cut first until the
    text fits ``limit`` characters. The whole report stays in ``report.json`` of the job's folder."""
    def prune(x, depth, max_list):
        if isinstance(x, dict):
            if depth <= 0:
                return f"<{len(x)} keys>"
            return {k: prune(v, depth - 1, max_list) for k, v in x.items()}
        if isinstance(x, list):
            if len(x) > max_list:
                last = x[-1] if not isinstance(x[-1], (list, dict)) else "<...>"
                return f"<{len(x)} values; last {last}>"
            if depth <= 0:
                return f"<{len(x)} items>"
            return [prune(v, depth - 1, max_list) for v in x]
        return x

    for depth, max_list in ((12, 16), (8, 8), (6, 4), (4, 3), (3, 2), (2, 1)):
        got = prune(report, depth, max_list)
        if len(json.dumps(got, default=str)) <= limit:
            return got
    return {"note": "the report is too large to summarise here; read report_file", "keys": list(report)[:50]
            if isinstance(report, dict) else None}


# ---------------------------------------------------------------------------- the wrapper process

def _launch(argv: list[str], cwd: Path, env: dict) -> subprocess.Popen:
    """Start the wrapper in its own session (process group), so that a run outlives the server that started it
    when the client stops the server; on Windows outside the server's job object where that is allowed."""
    kw = {"cwd": cwd, "env": env, "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
          "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        try:
            return subprocess.Popen(argv, creationflags=flags | 0x01000000, **kw)   # CREATE_BREAKAWAY_FROM_JOB
        except OSError:
            return subprocess.Popen(argv, creationflags=flags, **kw)
    return subprocess.Popen(argv, start_new_session=True, **kw)


def _alive(pid: int) -> bool:
    """Whether process ``pid`` is still running."""
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, int(pid))         # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259                       # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop(folder: Path) -> None:
    """Stop the command of a job (its process id is in ``pid.json``, written by the wrapper)."""
    import signal

    pid, end = None, time.monotonic() + 10.0
    while pid is None and time.monotonic() < end:     # a wrapper that has just started writes it in a moment
        try:
            pid = json.loads((folder / "pid.json").read_text(encoding="utf-8"))["pid"]
        except (OSError, ValueError, KeyError):
            if (folder / "exit.json").exists():
                return
            time.sleep(0.1)
    if pid is None:
        return
    try:
        os.kill(int(pid), signal.SIGTERM)
    except OSError:
        pass


def read_end(folder: Path, tries: int = 5) -> dict | None:
    """The job's ``exit.json`` (``None`` while it has not ended); read again briefly when it is caught half
    written."""
    path = Path(folder) / "exit.json"
    for i in range(tries):
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                return doc
        except (OSError, ValueError):
            pass
        time.sleep(0.2 * (i + 1))
    return {}


def read_report(folder: Path):
    """The JSON report a finished job printed: its ``result.json``, else parsed from its ``stdout.txt`` (which is
    all a job has until someone asks the job server for its result); ``None`` when there is none."""
    folder = Path(folder)
    try:
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    try:
        return parse_json_output((folder / "stdout.txt").read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def run_wrapped(folder: Path, argv: list[str]) -> int:
    """Run ``argv`` with its output in ``folder`` and record its end in ``exit.json`` (``python -m
    fluidcraft.agent.jobs <folder> -- <argv>``)."""
    from . import status_page

    folder = Path(folder)
    with open(folder / "stdout.txt", "wb") as out, open(folder / "stderr.txt", "wb") as err:
        child = subprocess.Popen(argv, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        (folder / "pid.json").write_text(json.dumps({"pid": child.pid}), encoding="utf-8")
        while True:                       # the live status pages of the job and of its folder, every few seconds
            status_page.write_job(folder)
            status_page.write_index(folder.parent)
            try:
                code = child.wait(timeout=status_page.REFRESH_S)
                break
            except subprocess.TimeoutExpired:
                continue
    (folder / "exit.json").write_text(json.dumps({"exit_code": code, "ended": time.time(),
                                                  "cancelled": (folder / "cancel").exists()}), encoding="utf-8")
    status_page.write_job(folder)
    status_page.write_index(folder.parent)
    return code


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        print("usage: python -m fluidcraft.agent.jobs <job folder> -- <command ...>", file=sys.stderr)
        sys.exit(2)
    sys.exit(run_wrapped(Path(sys.argv[1]), sys.argv[3:]))
