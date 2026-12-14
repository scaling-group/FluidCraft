"""The agent tools as plain Python functions (methods of :class:`Toolbox`), called by ``fluidcraft call``.

Every tool has a typed signature: ``fluidcraft call`` checks each argument against it (descriptions, enums,
bounds). Every tool returns a JSON object. Tools come in three kinds:

* read-only lookups that answer at once in this process: ``list_cases``, ``case_info``, ``list_cores``, ``advise``,
  ``read_certificate``;
* runs, started as local subprocesses behind a job handle (:mod:`.jobs`): ``score``, ``certify``, ``envs``,
  ``gradient`` and the gate tools. A run waits up to ``wait_seconds`` and then answers with the job's status; a
  finished job carries its result. ``job_status``, ``job_result``, ``job_cancel`` and ``list_jobs`` follow a job
  (``job_status`` and ``job_result`` wait for its end with ``wait_seconds``);
* gate tools (``gate``, ``geometry_check``, ``compose_check``, ``compose_gate``, ``operator_slots``,
  ``operator_init``, ``operator_gate``) run the command a harness gate adds to ``fluidcraft``
  (:mod:`.commands`); without that command they answer "not available in this build".

Each tool has a level (TOOL_LEVELS): a session started with ``--scope <scope>`` offers the tools up to that scope.
Level 0 reads and runs existing cases; level 1 adds the gates of a case variant (spec and geometry); level 2 the
composition gates; level 3 the operator gates. File arguments are paths inside the server's root folder.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field

from . import commands
from . import session
from .jobs import JOB_FOLDER, Jobs

from .. import core as _cores
from ..ref import ops as _ops

Core = Literal[_cores.NAMES]                        # the registered solver cores (fluidcraft.core.NAMES)

Convection = Literal[tuple(_ops.CONVECTION)]        # the schemes of this build (fluidcraft.ref.ops.CONVECTION)
Status = Literal["any", "code-verification", "validated", "report-only", "showcase"]
Geometry = Literal["cylinder", "sphere", "airfoil", "periodic-box", "annulus", "cavity", "step", "coldplate",
                   "micropillars", "eel", "ventricle", "valve", "channel"]
Body = Literal["none", "fixed", "prescribed", "free", "hinged", "deforming", "self-propelled"]
Heat = Literal["none", "forced", "conjugate", "buoyancy"]

OptCaseId = Annotated[Optional[str], Field(description="a catalogue id or a case id; may be omitted when spec is "
                                                       "given", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$",
                                           max_length=128)]
CaseId = Annotated[str, Field(description="a catalogue id (for example 'taylor-green-abc') or a case id from "
                                          "list_cases with bench=true (for example 'taylor_green_abc.run')",
                              pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$", max_length=128)]
CoreArg = Annotated[Core, Field(description="solver core: 'projection' (default, every case) or another core "
                                            "of list_cores, for the entries that core runs")]
ConvectionArg = Annotated[Optional[Convection], Field(description="default convection scheme of the run; omit "
                                                                  "for the reference layer's default (quick)")]
Quick = Annotated[bool, Field(description="the case's quick mode (default): a coarse, short run that shows the "
                                         "case starts and stays healthy, a health check; its numbers are not the "
                                         "validated result. quick=false runs the case at full size (cost_quote "
                                         "gives the time)")]
Wait = Annotated[float, Field(description="seconds to wait for the run before returning its job handle "
                                          "(0 returns at once; job_status with wait_seconds waits later)",
                              ge=0, le=600)]
WaitEnd = Annotated[float, Field(description="seconds to wait for the job to end (0, the default, answers at "
                                             "once); the answer comes as soon as the job ends", ge=0, le=600)]
SpecPath = ("path of a case specification file, a case.toml inside the root folder (for example "
            "'cases/my-variant/case.toml', as case_new writes it); case may then be omitted")
JobId = Annotated[str, Field(description="a job id returned by a run tool (for example 'job-0001-certify')",
                             pattern=r"^job-\d{4,}-[a-z_]+$")]


class AdviseSpec(BaseModel):
    """A problem stated field by field (every field optional)."""

    geometry: Optional[Geometry] = Field(None, description="body or domain shape")
    dim: Optional[Literal[2, 3]] = Field(None, description="spatial dimension")
    Re: Optional[float] = Field(None, gt=0, description="Reynolds number")
    Ra: Optional[float] = Field(None, gt=0, description="Rayleigh number")
    Pr: Optional[float] = Field(None, gt=0, description="Prandtl number")
    body: Optional[Body] = Field(None, description="body motion")
    heat: Optional[Heat] = Field(None, description="heat transfer")
    steady: Optional[bool] = Field(None, description="whether the flow is steady")
    target_error: Optional[float] = Field(None, gt=0, lt=1, description="target relative error (0.01 = 1%)")
    cells: Optional[float] = Field(None, gt=0, description="cells of the planned run (for the cost quote)")
    steps: Optional[float] = Field(None, gt=0, description="time steps of the planned run (for the cost quote)")


OutDt = Annotated[Optional[float], Field(description="output interval in the case's time units (default: the "
                                                   "user's setting on the run page, else the case's own)", gt=0,
                                       le=1000)]

TOOL_LEVELS = {
    "list_cases": 0, "case_info": 0, "list_cores": 0, "advise": 0, "plan": 0, "preview": 0, "look": 0, "refine": 0,
    "design": 0, "run_design": 0, "session_events": 0, "envelope": 0,
    "cost_quote": 0,
    "score": 0,
    "certify": 0,
    "read_certificate": 0, "job_status": 0, "job_result": 0, "job_cancel": 0, "list_jobs": 0, "envs": 0,
    "gradient": 0, "case_new": 1, "gate": 1, "geometry_check": 1, "compose_check": 2, "compose_gate": 2,
    "operator_slots": 3,
    "operator_init": 3, "operator_freeze": 3, "operator_gate": 3,
}

CLI = ["-m", "fluidcraft.cli"]
WORKER = ["-m", "fluidcraft.agent.worker"]
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
REV = r"^[A-Za-z0-9_./][A-Za-z0-9_./\-~^]*$"        # a commit, branch or other revision


@contextlib.contextmanager
def _quiet():
    """Keep anything printed by library code off standard output (the stdio transport of the server)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _summary(entry: dict) -> dict:
    ph = entry["physics"]
    return {"id": entry["id"], "title": entry["title"], "status": entry["status"],
            "bench_case": entry["bench_case"], "run": entry["entry"], "dim": ph["dim"], "geometry": ph["geometry"],
            "body": ph["body"], "heat": ph["heat"], "steady": ph["steady"],
            "cores": ["projection"] + sorted(entry.get("cores", {}))}


def _good_end(d: Path) -> bool:
    """A finished stage whose final state may start the next one: exit 0, its report passed (finite), and the
    state file there."""
    from .jobs import read_end, read_report

    end, rep = read_end(d) or {}, read_report(d)
    return (end.get("exit_code") == 0 and not end.get("cancelled") and isinstance(rep, dict)
            and rep.get("passed") is True and (d / "state.npz").is_file())


class Toolbox:
    """The tools of one server: ``root`` is the folder runs start in and file arguments live in; jobs are kept in
    ``workdir``; ``level`` is the session's level (0 to 3)."""

    def __init__(self, root: Path | str = ".", workdir: Path | str | None = None, level: int = 0,
                 max_running: int = 2):
        if level not in (0, 1, 2, 3):
            raise ValueError("level must be 0, 1, 2 or 3")
        self.root = Path(root).resolve()
        self.level = int(level)
        self.jobs = Jobs(Path(workdir) if workdir else self.root / ".fluidcraft" / "jobs", self.root,
                         max_running)
        self._tables = None

    def tools(self) -> dict:
        """``{name: bound method}`` of the tools of this session's level."""
        return {name: getattr(self, name) for name, lvl in TOOL_LEVELS.items() if lvl <= self.level}

    # ------------------------------------------------------------------ helpers

    def _path(self, path: str, must_exist: bool = True) -> Path:
        p = Path(path)
        p = (p if p.is_absolute() else self.root / p).resolve()
        inside = [self.root, self.jobs.workdir]
        if not any(p == d or d in p.parents for d in inside):
            raise ValueError(f"{path} is outside the server's root folder")
        if must_exist and not p.exists():
            raise FileNotFoundError(f"{path} does not exist")
        return p

    def _rel(self, p: Path) -> str:
        try:
            return p.relative_to(self.root).as_posix()
        except ValueError:
            return p.as_posix()

    # the files the server keeps in a job's folder; an out file of the same name would overwrite one of them
    JOB_FILES = frozenset({"job.json", "exit.json", "pid.json", "stdout.txt", "stderr.txt", "result.json",
                           "report.json", "cancel", "status.html"})

    def _out(self, out: str) -> str:
        """The file a run writes a copy of its result to (``--out``): a bare file name goes into the job's
        folder (not one of the files the server keeps there); a path ignored by git is kept; a path into the job
        folders (another job's) and any other path inside the root are refused."""
        if not re.search(r"[/\\]", out) and not Path(out).is_absolute():
            if not NAME.match(out) or set(out) == {"."}:
                raise ValueError(f"out={out!r}: a file name is letters, digits, '_', '.' and '-'")
            if out.lower() in self.JOB_FILES:
                raise ValueError(f"out={out!r} is a file the server keeps in the job's folder "
                                 f"({', '.join(sorted(self.JOB_FILES))}); choose another name, for example "
                                 f"'certificate.json'")
            return f"{JOB_FOLDER}/{out}"
        p = self._path(out, must_exist=False)
        work = self.jobs.workdir
        if p == work or work in p.parents:
            raise ValueError(f"out={out!r} lies in the job folders, where each job keeps its own files; give a "
                             f"bare file name to write into this job's folder")
        ignored = self._ignored(p)
        if ignored:
            return self._rel(p)
        if ignored is None:
            raise ValueError(
                f"out={out!r}: the root folder is not a git repository, so there is no working tree for gate to "
                f"check and no ignore rules to read; give a bare file name (for example 'certificate.json') to "
                f"write a copy into the job's folder, where the certificate is kept anyway as result.json.")
        raise ValueError(
            f"out={out!r} is inside the repository's working tree: gate checks every file there (untracked ones "
            f"too), and a file outside the allowed paths of the level fails judge.paths. The certificate is kept "
            f"anyway as result.json in the job's folder (read_certificate takes the job id); give a bare file name "
            f"(for example 'certificate.json') to write a copy into the job's folder.")

    def _ignored(self, p: Path):
        """Whether git ignores ``p`` in the root's repository; None when the root is not in a git work tree."""
        try:
            inside = subprocess.run(["git", "-C", str(self.root), "rev-parse", "--is-inside-work-tree"],
                                    capture_output=True, timeout=30)
            if inside.returncode != 0:
                return None
            r = subprocess.run(["git", "-C", str(self.root), "check-ignore", "-q", "--", self._rel(p)],
                               capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.returncode == 0

    def _registry(self):
        if self._tables is None:
            import jax

            jax.config.update("jax_enable_x64", True)
            from .. import cli

            with _quiet():
                tables = cli.discover_tables()
                self._tables = (tables, cli.discover_cases())
        return self._tables

    def _run(self, tool: str, words: list[str], args: dict, wait_seconds: float, worker: bool = False) -> dict:
        argv = (WORKER if worker else CLI) + words
        shown = ("python -m fluidcraft.agent.worker " if worker else "fluidcraft ") + " ".join(words)
        job = self.jobs.submit(tool, argv, args, shown)
        self.jobs.wait(job["id"], wait_seconds)
        return self.jobs.output(job["id"], tail_lines=20)

    @staticmethod
    def _top(core: str, convection: Optional[str]) -> list[str]:
        out = []
        if core != "projection":
            out += ["--core", core]
        if convection:
            out += ["--convection", convection]
        return out

    # ------------------------------------------------------------------ level 0: lookups

    def list_cases(self, core: CoreArg = "projection", status: Annotated[Status, Field(
                       description="only entries of this catalogue status")] = "any",
                   text: Annotated[str, Field(description="only entries whose id or title contains this text "
                                                          "(case-insensitive)", max_length=200)] = "",
                   bench: Annotated[bool, Field(description="also list every runnable case id of the "
                                                            "'fluidcraft score' registry")] = False) -> dict:
        """The catalogue of validated cases (id, title, status, case to run, physics, cores), optionally filtered;
        with bench=true also every runnable case id."""
        from ..harness import catalogue

        rows = []
        for e in catalogue.cases():
            if core != "projection":
                if core not in e.get("cores", {}):
                    continue
                e = catalogue.with_core(e, core)
            if status != "any" and e["status"] != status:
                continue
            if text and text.lower() not in (e["id"] + " " + e["title"]).lower():
                continue
            rows.append(_summary(e))
        out = {"core": core, "count": len(rows), "cases": rows,
               "statuses": {"code-verification": "judged against an exact or analytic solution",
                            "validated": "judged against at least two independent sources",
                            "report-only": "reported, not judged", "showcase": "reported, not judged"}}
        if bench:
            tables, _ = self._registry()
            from .. import cli

            dup = cli.ambiguous_names(tables)
            out["bench_cases"] = [f"{m}.{c}" for m, cases in tables.items() for c in cases]
            out["bench_note"] = ("a bare name (without the module) also works when no other module uses it; "
                                 f"{len(dup)} names are ambiguous")
        return out

    def case_info(self, case: CaseId, core: CoreArg = "projection") -> dict:
        """A case's catalogue entry (validated quantities with sources, grids, misses, recorded cost, knobs) and
        the docstrings of its run function."""
        from .. import cli
        from ..harness import catalogue

        tables, registry = self._registry()
        if core != "projection":
            key, entry = cli._core_case(case, core, tables, registry)
        else:
            key, entry = cli._harness_case(case, tables, registry)
        out = {"case": key, "core": core, "catalogue": entry,
               "cores": list(catalogue.cores_of(entry)) if entry else ["projection"],
               "docstrings": cli._docstrings(registry[key]) if key else None,
               "note": None if entry else "not in the catalogue of validated cases"}
        # the knobs a case.toml may set (name, kind, default, quick value, choices, recorded values, role, doc)
        try:
            from ..harness import envelope, knobs

            declared = envelope.declared_for(entry) if entry else None
            out["knobs"] = knobs.describe(declared) if declared else []
        except Exception as ex:          # a case module that does not import here: say so, keep the rest
            out["knobs"] = None
            out["knobs_note"] = f"{type(ex).__name__}: {ex}"
        return out

    def list_cores(self) -> dict:
        """The solver cores, the default, and the catalogue entries each core runs."""
        from .. import core as cores
        from ..harness import catalogue

        out = []
        for name, obj in cores.CORES.items():
            doc = (type(obj).__doc__ or "").strip().split("\n\n")[0]
            ids = [e["id"] for e in catalogue.cases()
                   if name == catalogue.DEFAULT_CORE or name in e.get("cores", {})]
            out.append({"name": name, "about": " ".join(doc.split()), "catalogue_entries": ids,
                        "how": "default" if name == cores.DEFAULT else f"core='{name}' in score, certify, "
                                                                        "case_info, list_cases"})
        return {"default": cores.DEFAULT, "cores": out}

    def advise(self, description: Annotated[str, Field(description="the problem in one sentence, for example "
                                                                    "'3D sphere at Re 300, wake shedding'",
                                                        max_length=2000)] = "",
               spec: Annotated[Optional[AdviseSpec], Field(description="the problem field by field (instead of "
                                                                       "a description)")] = None,
               top: Annotated[int, Field(description="number of matches", ge=1, le=10)] = 3) -> dict:
        """The nearest catalogue cases for a problem: why each matches and how it differs, a grid from the
        recorded ladder, a cost quote from recorded runs (one H200), and notes where another tool fits better."""
        from ..harness import advise as adv

        if spec is not None:
            query = spec.model_dump(exclude_none=True) if isinstance(spec, BaseModel) else dict(spec)
        elif description.strip():
            query = description
        else:
            raise ValueError("advise needs a description or a spec")
        return adv.advise(query, top=top)

    def envelope(self, case: Annotated[Optional[str], Field(description="a catalogue id or case id (or give spec)",
                                                            pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$",
                                                            max_length=128)] = None,
                 spec: Annotated[Optional[str], Field(description=SpecPath, max_length=512)] = None,
                 quick: Annotated[bool, Field(description="the knob values of the quick mode")] = False) -> dict:
        """The distance of a case or a case specification from its catalogue entry's validated envelope, axis by
        axis, and the envelope class (inside, adjacent, outside); nothing runs (``fluidcraft envelope``)."""
        if not commands.has("envelope"):
            return commands.unavailable("envelope")
        if not case and not spec:
            raise ValueError("envelope needs a case or a spec")
        words = ["envelope"] + ([case] if case else [])
        words += (["--spec", self._rel(self._path(spec))] if spec else []) + (["--quick"] if quick else [])
        return self._stage("envelope", words, {"case": case, "spec": spec, "quick": quick}, 120)

    def plan(self, scope: Annotated[Literal["catalogue", "spec", "compose", "operator"], Field(
                 description="the scope of the change: catalogue (run a catalogue case), spec (a case variant), "
                             "compose (a composition), operator (an operator change)")],
             spec: Annotated[Optional[str], Field(description="the case.toml (levels 0 and 1)", max_length=512)] = None,
             composition: Annotated[Optional[str], Field(description="the compose.toml (level 2)",
                                                         max_length=512)] = None,
             operator: Annotated[Optional[str], Field(description="the operator change's name (level 3)",
                                                      pattern=NAME.pattern)] = None,
             probe: Annotated[bool, Field(description="also run the case's quick mode here (about one to two "
                                                      "minutes) and rescale the cost model by its nanoseconds per "
                                                      "cell-step")] = False) -> dict:
        """How long the work will take, before any run starts: the stages the level needs, in order (L1: geometry
        check, quick certificate, full certificate on the grid ladder, gate; L2: compose check, compose gate, gate;
        L3: operator gate with the full test suite, gate), each with estimate_s, range_s and the basis (runs
        measured on this machine, runs recorded on one H200, the cost model from the case's knobs, or a coarse
        probe), the total, a one-line message to give the user and status_page, a live page of the runs (refreshing
        itself) the user can open. Long runs are normal: call plan first, tell the user the expected time and the
        status page, then wait for each run with job_status/job_result and wait_seconds. Never abandon a long stage
        on your own; a run past its upper estimate is reported to the user, who may stop it with job_cancel."""
        from ..harness import plan as plan_mod
        from ..harness.gate_pipeline import SCOPES

        level = SCOPES.index(scope)
        spec_path = self._path(spec) if spec else None
        comp = self._rel(self._path(composition)) if composition else None
        report = None
        if probe and spec_path is not None:
            job = self._run("score", ["score", "--quick", "--spec", self._rel(spec_path)],
                            {"spec": spec, "quick": True, "probe": True}, 600)
            report = job.get("result") if isinstance(job.get("result"), dict) else None
            if report is None:
                out = plan_mod.plan(level, spec_path=spec_path, compose=comp, operator=operator,
                                    workdir=self.jobs.workdir)
                out["notes"].append(f"probe: the quick run did not finish in 600 s ({job.get('job_id')}); "
                                    f"the estimates are the recorded ones")
                return self._with_page(out)
        out = plan_mod.plan(level, spec_path=spec_path, compose=comp, operator=operator, workdir=self.jobs.workdir,
                            probe_report=report)
        return self._with_page(out)

    def preview(self, target: Annotated[str, Field(description="a catalogue id (sphere-re100-3d), a case.toml or a "
                                                               "compose.toml (paths inside the repository)",
                                                   max_length=512)]) -> dict:
        """The setup before anything is computed (seconds, on the CPU; no solver, no GPU): the box and its size,
        the body placed in it, every face's boundary type (inflow, outflow, walls, heated or insulated), gravity
        for a composition, the grid of each ladder level, the GPU memory each grid needs here, and the plan's
        estimate per step and in total. It writes three slice pictures and the body's surface points, and the run
        page shows them in its Setup section with a 3D view. After writing or editing a case.toml or a
        compose.toml: call preview, describe the setup to the user in a few words with the run page link, change
        the file as they ask and preview again, and start no run (certify, score, gate) before the user says the
        setup is right."""
        out = self._preview(target)
        if "preview" in out:
            session.log(self.jobs.workdir, "agent", "preview", target=out.get("target"), preview=out["preview"])
        return out

    def _preview(self, target: str) -> dict:
        import os
        import re
        import subprocess
        import time

        if target.endswith(".toml"):
            path = self._path(target)
            if not path.exists():
                raise ValueError(f"{target}: no such file")
            arg = self._rel(path)
        elif re.fullmatch(r"[a-z0-9][a-z0-9.\-]*", target or ""):
            path, arg = None, target
        else:
            raise ValueError("target: a catalogue id or the path of a case.toml or a compose.toml")
        base = self.jobs.workdir / "previews"
        base.mkdir(parents=True, exist_ok=True)
        n = 1 + max([int(d.name) for d in base.glob("[0-9][0-9][0-9][0-9]") if d.is_dir()] or [0])
        folder = base / f"{n:04d}"
        env = dict(os.environ, JAX_PLATFORMS="cpu")          # a preview never touches the GPU
        p = subprocess.run([sys.executable, "-m", "fluidcraft.harness.preview", arg, "--out", str(folder),
                            "--root", str(self.root)], cwd=self.root, env=env, capture_output=True, text=True,
                           timeout=300)
        if p.returncode != 0 or not (folder / "setup.json").exists():
            return {"error": "the preview did not finish", "stderr": p.stderr[-3000:]}
        setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
        (base / "latest.json").write_text(json.dumps({"n": n, "folder": f"previews/{n:04d}", "target": arg,
                                                      "time": time.time()}), encoding="utf-8")
        out = {"preview": n, "target": arg, "case": setup.get("case"), "box": setup.get("box"),
               "body": setup.get("body"), "faces": setup.get("faces"), "gravity": setup.get("gravity"),
               "grids": [{k: g.get(k) for k in ("name", "h", "cells", "count", "cells_per_length")}
                         for g in setup.get("grids") or []],
               "memory": setup.get("memory"), "estimate": (setup.get("plan") or {}).get("message"),
               "files": [f"{self._rel(folder)}/{f}" for f in ["setup.json", "body_points.json"]
                         + [x["file"] for x in setup.get("slices") or []]],
               "next": "describe the setup to the user in a few words with the run page link, change the file as "
                       "they ask and call preview again; start no run before they say the setup is right"}
        try:                       # the plan of the same case beside the jobs: the run page's steps follow it
            from ..harness import plan as plan_mod

            if path is not None and setup.get("kind") == "composition":
                self._with_page(plan_mod.plan(2, compose=arg, workdir=self.jobs.workdir))
            elif path is not None:
                self._with_page(plan_mod.plan(int(setup.get("level") or 1), spec_path=path,
                                              workdir=self.jobs.workdir))
        except Exception:  # noqa: BLE001 - the preview stands without the plan file
            pass
        page = getattr(self.jobs, "run_page_url", None)
        if page:
            out["run_page"] = page
        return out

    def look(self, target: Annotated[str, Field(description="a catalogue id or a case.toml (a path inside the "
                                                            "repository)", max_length=512)],
             history_dt: OutDt = None, frame_dt: OutDt = None, state_every: OutDt = None,
             wait_seconds: Wait = 0) -> dict:
        """The first look, the first run after the user's OK: the case's coarsest grid for a short physical time
        (long enough for the flow to form), with frames every few seconds on the run page and a film at the end;
        seconds to a few minutes, also on a laptop. It is not a certificate. Show the user the film, then offer the
        next step with its estimate (plan): the quick certificate, the full certified ladder (here, or on a server
        GPU), or fewer ladder levels; the user picks (``fluidcraft look``). The output intervals (force history
        sample, frames, checkpoint) are the user's: a rough default here; after the first look report the period
        of C_L and the suggested interval from the run page, and let the user confirm or change it."""
        out = self._look(target, wait_seconds, self._output(history_dt=history_dt, frame_dt=frame_dt,
                                                            state_every=state_every))
        if out.get("job_id"):
            session.log(self.jobs.workdir, "agent", "start", stage="first_look", job=out["job_id"])
        return out

    def _output(self, **given) -> dict:
        """The output intervals of a run: those given, else the user's setting (``session/output.json``)."""
        from ..harness import ladder

        out = ladder.output_settings(self.jobs.workdir)
        out.update({k: float(v) for k, v in given.items() if v is not None})
        return out

    def _look(self, target: str, wait_seconds: float, output: dict | None = None) -> dict:
        from ..harness import ladder

        arg = self._rel(self._path(target)) if target.endswith(".toml") else target
        output = self._output() if output is None else output
        return self._stage("look", ["look", arg] + ladder.output_flags(output), {"target": arg, "output": output},
                           wait_seconds)

    def refine(self, target: Annotated[str, Field(description="the case of the first look: a catalogue id or a "
                                                              "case.toml", max_length=512)],
               resolution: Annotated[int, Field(description="cells per length of the grid: a finer grid of the "
                                                            "case's ladder, or the first look's own to extend it",
                                                ge=2, le=1024)],
               duration: Annotated[float, Field(description="time to run, in the case's units (a few periods: "
                                                            "the user's choice)", gt=0, le=10000)],
               stage: Annotated[Optional[Literal["extend", "refine", "long"]], Field(
                   description="extend (the first look's grid, continued), refine (a finer grid) or long (long "
                               "statistics); default from resolution")] = None,
               from_job: Annotated[Optional[str], Field(description="the job whose final state to start from "
                                                                    "(default: the newest look or refine of this "
                                                                    "case)", pattern=r"^job-\d{4,}-[a-z_]+$")] = None,
               history_dt: OutDt = None, frame_dt: OutDt = None, state_every: OutDt = None,
               wait_seconds: Wait = 0) -> dict:
        """One stage of the ladder after the first look: the grid with ``resolution`` cells per length, started from the
        final state of the last stage (interpolated onto the new grid, then projected), for ``duration``. Its
        numbers (mean and amplitude of the force coefficients over the last periods, Strouhal number, the change
        from period to period) and their difference to the previous stage show on the run page. Offer the user
        the choices with their cells, memory and time (plan: choices), and start only the one they pick; report
        the numbers, the difference to the previous stage and the next choices, and never call a result good
        enough for them (``fluidcraft refine``)."""
        out = self._refine(target, resolution, duration, from_job, stage, wait_seconds,
                           self._output(history_dt=history_dt, frame_dt=frame_dt, state_every=state_every))
        if out.get("job_id"):
            session.log(self.jobs.workdir, "agent", "start", stage=stage or "refine", job=out["job_id"], d=resolution,
                        duration=duration)
        return out

    def design(self, target: Annotated[str, Field(description="the case: a case.toml (a path inside the "
                                                              "repository) or a catalogue id", max_length=512)]
               ) -> dict:
        """The resolution of the experiment the case file describes: its validation case (same main physics,
        numbers within a factor of about 3), the recommended grid (the coarsest on which the validation case lies
        within 1% of the published results) with the accuracy to expect there and this machine's time for this
        case, and the same for the other grids of the validation case's ladder, for a user who wants to change it.
        Show the user the experiment as written (preview) together with this: the recommended resolution, its
        accuracy and time, and any note that the box or the physics differ from the validation case's (``words``).
        The user may change the resolution or anything else; then run it with run_design (``fluidcraft design``)."""
        return self._design(target)

    def run_design(self, target: Annotated[str, Field(description="the case.toml of the experiment", max_length=512)],
                   d: Annotated[Optional[int], Field(description="the resolution (a grid of the design, cells per "
                                                                 "reference length); default: the case's own, else "
                                                                 "the recommended one", ge=1, le=4096)] = None
                   ) -> dict:
        """Run the experiment as the case file describes it, at resolution ``d``: write that grid and the
        validation case's numerical settings (wall treatment, convection) into the case file, then run it (for a
        staged case the first look and then that grid from the first look's state, in one go). The box and the
        physics stay as the user set them. Report the jobs and the run page; the numbers come at the end
        (session_events and the run page show progress)."""
        return self._run_design(target, d, "agent")

    def _look_estimate(self) -> float | None:
        try:
            latest = json.loads((self.jobs.workdir / "previews" / "latest.json").read_text(encoding="utf-8"))
            setup = json.loads((self.jobs.workdir / latest["folder"] / "setup.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        for s in (setup.get("plan") or {}).get("stages") or []:
            if s.get("stage") == "first_look" and s.get("estimate_s"):
                return float(s["estimate_s"])
        return None

    def _design(self, target: str) -> dict:
        from ..harness import ladder, menu
        from ..harness.look import _target

        arg = self._rel(self._path(target)) if target.endswith(".toml") else target
        bench, spec = _target(arg, self.root)
        m = menu.design(bench, spec, ladder.measured(self.jobs.workdir), self._look_estimate(),
                        runs_here=session.chosen_runs(self.jobs.workdir, arg))
        if m is None:
            return {"available": False, "target": arg,
                    "reason": f"{bench} has no validation case with a grid ladder yet: say so, and offer the "
                              "stage-by-stage choices (plan) instead"}
        m.update(available=True, target=arg, words=menu.words(m))
        page = getattr(self.jobs, "run_page_url", None)
        if page:
            m["run_page"] = page
        return m

    def _run_design(self, target: str, d: int | None, source: str) -> dict:
        from ..harness import ladder, menu
        from ..harness.look import _target

        if not str(target).endswith(".toml"):
            raise ValueError("run_design runs a case.toml: write one for the experiment first (case_new), then "
                             "preview it")
        m = self._design(target)
        if not m.get("available"):
            raise ValueError(m.get("reason") or "no design")
        arg = m["target"]
        unit = m["anchor"].get("unit") or "D/h"
        rows = {r["d"]: r for r in m["resolutions"]}
        d = d if d is not None else (m["current"] if m["current"] is not None else (m["recommended"] or {}).get("d"))
        if d not in rows:
            raise ValueError(f"no resolution {unit} {d}: the design has {', '.join(str(x) for x in rows)}")
        row = rows[d]
        bench, spec = _target(arg, self.root)
        vals = ladder.values(bench, spec)
        want = dict(m["numerics"], **row["set"])
        changes = {k: menu.fmt(v) for k, v in want.items() if k not in vals or not menu._same(vals[k], v)}
        edited = None
        if changes:
            edited = session.edit(self.root, self.jobs.workdir, arg, changes)
            if not edited["ok"]:
                raise ValueError("could not set the resolution and the validated settings: " + "; ".join(
                    f"{k} {v}" for k, v in edited["errors"].items()))
            pv = self._preview(arg)
            session.log(self.jobs.workdir, source, "edit", file=edited.get("file"), diff=edited["diff"],
                        why=f"resolution {unit} {d} and the validation case's numerical settings",
                        preview=pv.get("preview"))
            m = self._design(arg)
            row = {r["d"]: r for r in m["resolutions"]}[d]
        jobs = []
        if m["plan_kind"] == "run":
            conv = (m["anchor"].get("settings") or {}).get("convection")
            out = self.score(spec=arg, quick=False, convection=conv, wait_seconds=0)
            if not out.get("job_id"):
                raise ValueError(f"the run did not start: {out.get('error') or out.get('message') or out}")
            jobs.append(out["job_id"])
        else:
            if not m["first_look_done"]:
                out = self._look(arg, 0)
                if not out.get("job_id"):
                    raise ValueError(f"the first look did not start: {out.get('error') or out}")
                jobs.append(out["job_id"])
            last = row["plan"][-1]
            out = self._refine(arg, int(last["d"]), float(last["duration"]), None, last["stage"], 0, chain=True)
            if not out.get("job_id"):
                raise ValueError(f"the stage did not start: {out.get('error') or out}")
            jobs.append(out["job_id"])
        session.log(self.jobs.workdir, source, "run_design", d=d, estimate_s=row["estimate_s"],
                    accuracy=row["accuracy"]["words"], jobs=jobs)
        return {"ok": True, "d": d, "jobs": jobs, "estimate_s": row["estimate_s"],
                "edited": edited and edited["diff"], "accuracy": row["accuracy"]["words"],
                "run_page": getattr(self.jobs, "run_page_url", None),
                "next": "tell the user the experiment runs at %s %d, with its time and the run page; report the "
                        "numbers when it ends, beside the accuracy the validation case gives at this resolution"
                        % (unit, d)}

    def _last_state(self, target: str, from_job: str | None, running: bool = False) -> Path | None:
        """The saved state of ``from_job``, else of the newest finished look or refine of ``target`` (``running``:
        also of one still running, whose state is written when it ends)."""
        cands = []
        for d in sorted(self.jobs.workdir.glob("job-*"), key=lambda d: d.name):
            if from_job is not None and d.name != from_job:
                continue
            rec = {}
            try:
                rec = json.loads((d / "job.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ended = (d / "exit.json").exists()
            alive = running and not ended and rec.get("status") in ("queued", "running")
            if rec.get("tool") not in ("look", "refine") or not (ended or alive):
                continue
            if ended and not _good_end(d):             # failed, stopped or diverged: never a start
                continue
            if from_job is None and (rec.get("args") or {}).get("target") not in (target, None):
                continue
            cands.append(d / "state.npz")
        return cands[-1] if cands else None

    def _refine(self, target: str, d: int, duration: float, from_job, stage, wait_seconds: float,
                output: dict | None = None, chain: bool = False) -> dict:
        from ..harness import ladder

        arg = self._rel(self._path(target)) if target.endswith(".toml") else target
        state = self._last_state(arg, from_job, running=stage == "extend" or chain)
        if state is None:
            raise ValueError("no saved state to start from: run the first look first (look), or name a finished "
                             "look or refine job (from_job)")
        words = ["refine", arg, "--resolution", str(int(d)), "--duration", repr(float(duration)), "--from", self._rel(state)]
        if stage:
            words += ["--stage", stage]
        output = self._output() if output is None else output
        words += ladder.output_flags(output)
        return self._stage("refine", words, {"target": arg, "d": int(d), "duration": float(duration),
                                             "stage": stage, "from": state.parent.name, "output": output},
                           wait_seconds)

    def _certify_case(self, target: str) -> dict:
        """The full certificate of the case (the run page's "Certified ladder")."""
        if target.endswith(".toml"):
            return self.certify(spec=target, quick=False, wait_seconds=0)
        return self.certify(case=target, quick=False, wait_seconds=0)

    def session_events(self, since: Annotated[int, Field(description="the last event number already read (0: "
                                                                     "all)", ge=0)] = 0) -> dict:
        """What the user did on the run page since ``since``: edits of the case (with the diff), undo, stages they
        started or stopped, "stop here" and their notes ("Tell the agent"), with times; the agent's own previews
        and runs are listed too (source "agent"). Call it before every reply and at the end of every stage, and
        take the user's page actions as their decisions: an edit is the new setup, a started stage is their
        choice, a note is their message."""
        return session.events(self.jobs.workdir, since)

    def _with_page(self, out: dict) -> dict:
        """Keep the plan beside the jobs and point to the live status page of the job folder."""
        from . import status_page

        try:
            self.jobs.workdir.mkdir(parents=True, exist_ok=True)
            (self.jobs.workdir / status_page.PLAN_FILE).write_text(json.dumps(out, indent=1, default=str),
                                                               encoding="utf-8")
            page = status_page.write_index(self.jobs.workdir)
            out["status_page"] = self._rel(page)
            page = getattr(self.jobs, "run_page_url", None)
            if page:
                out["run_page"] = out["status_url"] = page
            out["message"] += f"; live status: {out.get('run_page') or out['status_page']}"
        except OSError:
            pass
        return out

    def cost_quote(self, case: Annotated[str, Field(description="a catalogue id", pattern=r"^[a-z0-9][a-z0-9\-]*$",
                                                    max_length=128)],
                   cells: Annotated[Optional[float], Field(description="cells of the planned grid", gt=0)] = None,
                   cells_per_length: Annotated[Optional[float], Field(description="cells per reference length",
                                                                      gt=0)] = None,
                   T: Annotated[Optional[float], Field(description="simulated time (reference time units)",
                                                       gt=0)] = None,
                   Re: Annotated[Optional[float], Field(description="Reynolds number", gt=0)] = None,
                   steps: Annotated[Optional[float], Field(description="time steps (instead of deriving them)",
                                                           gt=0)] = None,
                   ratio: Annotated[Optional[float], Field(description="grid refinement ratio of the three-grid "
                                                                       "ladder", gt=1)] = None,
                   cfl: Annotated[Optional[float], Field(description="CFL number", gt=0)] = None) -> dict:
        """Quick, finest-grid and three-grid cost of a catalogue case from the recorded runs (one H200) or this
        machine's calibration (``fluidcraft cost quote``)."""
        if not commands.has("cost_quote"):
            return commands.unavailable("cost_quote")
        words = ["cost", "quote", case]
        for flag, v in (("--cells", cells), ("--cells-per-length", cells_per_length), ("--T", T), ("--Re", Re),
                        ("--steps", steps), ("--ratio", ratio), ("--cfl", cfl)):
            if v is not None:
                words += [flag, repr(float(v))]
        return self._stage("cost_quote", words + ["--json"], {"case": case, "cells": cells, "steps": steps}, 120)

    def read_certificate(self, source: Annotated[str, Field(
            description="a certificate JSON file (path inside the root folder) or the job id of a certify or "
                        "gate job", min_length=1, max_length=512)]) -> dict:
        """A stored certificate with a digest: schema, verdict, failed and not-applicable checks, what it says
        and what it does not say, and for schema 2 the trust envelope and the missing required checks."""
        if re.fullmatch(r"job-\d{4,}-[a-z_]+", source):
            res = self.jobs.output(source, tail_lines=0)
            cert = res.get("result")
            if cert is None and res.get("result_file"):
                cert = json.loads(self._path(res["result_file"]).read_text(encoding="utf-8"))
            if cert is None:
                raise ValueError(f"job {source} has no certificate (status {res['status']})")
            origin = f"job {source}"
        else:
            p = self._path(source)
            cert = json.loads(p.read_text(encoding="utf-8"))
            origin = self._rel(p)
        if not isinstance(cert, dict) or not str(cert.get("certificate", "")).startswith("fluidcraft-certificate"):
            raise ValueError(f"{origin} is not a fluidcraft certificate (no 'certificate' schema field)")
        checks = cert.get("checks") or []
        digest = {"schema": cert["certificate"], "verdict": cert.get("verdict"),
                  "subject": cert.get("subject") or {k: cert.get(k) for k in ("case", "catalogue_id",
                                                                             "catalogue_status", "mode")},
                  "checks": len(checks),
                  "failed": [c.get("name") for c in checks if c.get("verdict") == "fail"],
                  "not_applicable": [{"name": c.get("name"), "note": c.get("note")} for c in checks
                                     if c.get("verdict") == "n/a"],
                  "says": cert.get("says"), "does_not_say": cert.get("does_not_say")}
        if cert["certificate"].endswith("/2"):
            digest["required_missing"] = (cert.get("summary") or {}).get("required_missing")
            digest["trust"] = cert.get("trust")
            digest["self_reported"] = [c.get("name") for c in checks if c.get("counts") is False]
        else:
            digest["note"] = ("schema 1 names the case and its catalogue entry, not the parameters a changed case "
                              "ran with")
        return {"source": origin, "digest": digest, "certificate": cert}

    # ------------------------------------------------------------------ level 0: runs

    def score(self, case: OptCaseId = None, quick: Quick = True, core: CoreArg = "projection",
              convection: ConvectionArg = None,
              spec: Annotated[Optional[str], Field(description=SpecPath + "; needs a build whose score has --spec",
                                                   max_length=512)] = None,
              wait_seconds: Wait = 60) -> dict:
        """Run one case (``fluidcraft score``) as a local job and return its JSON report when it finishes within
        wait_seconds, otherwise the job handle. The case is a catalogue or case id, or a case.toml given as spec.
        quick (the default) is a health check on a coarse grid, not the validated result."""
        if not case and not spec:
            raise ValueError("score needs a case or a spec")
        words = self._top(core, convection) + ["score"] + ([case] if case else []) + (["--quick"] if quick else [])
        if spec is not None:
            if not commands.has_flag("score", "--spec"):
                return {"available": False, "tool": "score",
                        "message": "not available in this build: this fluidcraft score has no --spec option"}
            words += ["--spec", self._rel(self._path(spec))]
        return self._run("score", words, {"case": case, "quick": quick, "core": core, "convection": convection,
                                          "spec": spec}, wait_seconds)

    def certify(self, case: OptCaseId = None, quick: Quick = True, core: CoreArg = "projection",
                convection: ConvectionArg = None,
                report: Annotated[Optional[str], Field(description="certify this stored report (path inside the "
                                                                   "root folder) instead of running the case",
                                                       max_length=512)] = None,
                spec: Annotated[Optional[str], Field(description=SpecPath + "; needs a build whose certify has "
                                                                            "--spec", max_length=512)] = None,
                out: Annotated[Optional[str], Field(description=(
                    "also write a copy of the certificate to this file. A bare file name (for example "
                    "'certificate.json'; not one of the files the server keeps there, such as result.json or "
                    "report.json) goes into the job's folder; a path into the job folders or inside the "
                    "repository's working tree is refused (gate checks every file there, and a stray file fails "
                    "judge.paths); a path git ignores is allowed. Without out the certificate is kept anyway, as "
                    "result.json in the job's "
                    "folder (read_certificate takes the job id)"), max_length=512)] = None,
                wait_seconds: Wait = 60) -> dict:
        """Run a case (or read a stored report) and return its certificate: every check with value, threshold
        and verdict. Exit code 0 pass, 1 fail, 3 unavailable (the case cannot start here), 4 incomplete. The case
        is a catalogue or case id, or a case.toml given as spec. quick (the default) is a health check on a
        coarse grid: its certificate says the run is healthy, not that the result is validated; a spec whose
        [run] says quick = true runs quick whatever quick says here. The certificate is kept as result.json in
        the job's folder and the case's report (its results, for example the force coefficients of every grid)
        as report.json; a finished job's answer names it as report_file and carries report_summary, the
        report's numbers with long histories shortened to their length and last value."""
        if not case and not spec:
            raise ValueError("certify needs a case or a spec")
        words = self._top(core, convection) + ["certify"] + ([case] if case else []) + (["--quick"] if quick else [])
        if report is not None:
            words += ["--report", self._rel(self._path(report))]
        if spec is not None:
            if not commands.has_flag("certify", "--spec"):
                return {"available": False, "tool": "certify",
                        "message": "not available in this build: this fluidcraft certify has no --spec option"}
            words += ["--spec", self._rel(self._path(spec))]
        if out is not None:
            words += ["--out", self._out(out)]
        if report is None and commands.has_flag("certify", "--report-out"):
            words += ["--report-out", f"{JOB_FOLDER}/report.json"]      # the results, beside the certificate
        return self._run("certify", words, {"case": case, "quick": quick, "core": core, "convection": convection,
                                            "report": report, "spec": spec, "out": out}, wait_seconds)

    def envs(self, n: Annotated[int, Field(description="number of environments in the batch", ge=1, le=1024)] = 4,
             re: Annotated[list[float], Field(description="Reynolds number of each environment (one value for all, "
                                                          "or n values); at least re_min", min_length=1,
                                              max_length=1024)] = [100.0],
             alpha: Annotated[list[float], Field(description="rotation rate of the cylinder of each environment, "
                                                             "Omega D / (2 Ubar), held over the run (one value or "
                                                             "n values)", min_length=1, max_length=1024)] = [0.0],
             calls: Annotated[int, Field(description="calls of step()", ge=1, le=10_000)] = 2,
             control_steps: Annotated[int, Field(description="solver steps per call of step()", ge=1,
                                                 le=10_000)] = 5,
             level: Annotated[Literal[-1, 0, 1, 2], Field(description="grid level of the B2 channel: -1 smoke "
                                                                      "test, 0, 1, 2 give D/h 15.1, 30.2, 60.5")] = -1,
             re_min: Annotated[float, Field(description="lowest Reynolds number of the batch (sets dt)",
                                            gt=0)] = 50.0,
             backend: Annotated[Literal["ref", "cuda"], Field(
                 description="'ref': jax.vmap of the reference step (runs on a CPU); 'cuda': the whole-step CUDA "
                             "solver with its environment axis (needs the CUDA layer)")] = "ref",
             check: Annotated[bool, Field(description="also march the first and last environment alone with the "
                                                      "reference step and compare the forces")] = True,
             wait_seconds: Wait = 120) -> dict:
        """Batched environments (fluidcraft.cylinder_envs2d): n channels with a rotating cylinder (Schaefer-Turek 2D-2
        geometry) marched together; returns per-environment drag and lift, CG iterations, and the batch-against-
        single comparison."""
        args = {"n": n, "re": list(re), "alpha": list(alpha), "calls": calls, "control_steps": control_steps,
                "level": level, "re_min": re_min, "backend": backend, "check": check}
        for name in ("re", "alpha"):
            if len(args[name]) not in (1, n):
                raise ValueError(f"{name} needs 1 or n = {n} values, got {len(args[name])}")
        return self._run("envs", ["envs", json.dumps(args, separators=(",", ":"))], args, wait_seconds,
                         worker=True)

    def gradient(self,
                 inflow: Annotated[float, Field(description="inflow amplitude a (peak speed factor)", gt=0,
                                                le=4)] = 1.0,
                 radius: Annotated[float, Field(description="cylinder radius R (channel height 1)", ge=0.06,
                                                le=0.2)] = 0.12,
                 heave: Annotated[float, Field(description="heave amplitude A", ge=0, le=0.1)] = 0.05,
                 rotation: Annotated[float, Field(description="rotation rate Omega", ge=-5, le=5)] = 0.5,
                 nsteps: Annotated[int, Field(description="time steps of the objective", ge=1, le=400)] = 10,
                 check: Annotated[bool, Field(description="also compare each derivative with a central "
                                                          "difference")] = True,
                 wait_seconds: Wait = 120) -> dict:
        """Value and gradient, by reverse-mode differentiation through the time steps of the JAX reference layer
        (fluidcraft.ref.adjoint), of the window kinetic energy behind a heaving, rotating cylinder in a channel,
        with respect to inflow amplitude, radius, heave amplitude and rotation rate; with central-difference
        checks."""
        args = {"inflow": inflow, "radius": radius, "heave": heave, "rotation": rotation, "nsteps": nsteps,
                "check": check}
        return self._run("gradient", ["gradient", json.dumps(args, separators=(",", ":"))], args, wait_seconds,
                         worker=True)

    # ------------------------------------------------------------------ jobs

    def job_status(self, job_id: JobId, wait_seconds: WaitEnd = 0) -> dict:
        """Status of a job: queued (queue says why: the running jobs it waits for and the jobs ahead of it),
        running, detached, finished (with exit_code), cancelled or lost. seconds counts from the start of the
        run, queued_seconds is the time it waited for a slot, and sharing_with lists other jobs of this server
        that ran at the same time (they share the machine's GPU and CPU, so each takes longer than alone). With
        wait_seconds, waits up to that long for the job to end and answers as soon as it does: the way to wait for
        a run. Some clients send the next call to this server only when the current one has answered, so a call
        that waits also holds the calls after it."""
        if wait_seconds > 0:
            return self.jobs.wait(job_id, wait_seconds)
        return self.jobs.status(job_id)

    def job_result(self, job_id: JobId,
                   tail_lines: Annotated[int, Field(description="lines of error output to include", ge=0,
                                                    le=400)] = 40,
                   wait_seconds: WaitEnd = 0) -> dict:
        """Status and result of a job (the JSON it printed), with the last lines of its error output; the status
        fields are those of job_status. With wait_seconds, waits up to that long for the job to end first."""
        if wait_seconds > 0:
            self.jobs.wait(job_id, wait_seconds)
        return self.jobs.output(job_id, tail_lines)

    def job_cancel(self, job_id: JobId) -> dict:
        """Stop a queued or running job."""
        return self.jobs.cancel(job_id)

    def list_jobs(self) -> dict:
        """Every job of this server with its status."""
        return {"jobs": self.jobs.list(), "max_running": self.jobs.max_running}

    # ------------------------------------------------------------------ gates

    def _stage(self, tool: str, words: list[str], args: dict, wait_seconds: float) -> dict:
        if not commands.has(tool):
            return commands.unavailable(tool)
        out = self._run(tool, words, args, wait_seconds)
        return {"available": True, **out}

    def gate(self, scope: Annotated[Literal["spec", "compose", "operator"], Field(
                 description="scope of the change to gate (at most the session's scope)")],
             candidate: Annotated[Optional[str], Field(description="a commit, branch or patch file; omit for the "
                                                                   "working tree of the root's repository, "
                                                                   "untracked files included", max_length=512,
                                                       pattern=r"^[A-Za-z0-9_./][A-Za-z0-9_./\-~^]*$")] = None,
             judge: Annotated[Optional[str], Field(description="the judge revision whose gate code and thresholds "
                                                               "decide (default: main)", max_length=128,
                                                   pattern=r"^[A-Za-z0-9_./][A-Za-z0-9_./\-~^]*$")] = None,
             seed: Annotated[Optional[int], Field(description="seed of the held-out checks (to reproduce a "
                                                              "certificate)", ge=0)] = None,
             suite_run: Annotated[Optional[str], Field(description="level 3: the full-suite run directory of the same "
                                                                   "code (suite/ in the folder of an operator_gate "
                                                                   "job run with run_suite)", max_length=1024)] = None,
             wait_seconds: Wait = 60) -> dict:
        """Run every gate of a level on the candidate change in a checkout of the judge (``fluidcraft gate``) and
        return the certificate. The judge is main unless judge names another revision. Without candidate the
        change is the working tree of the root's repository: committed, uncommitted and untracked files (not the
        git-ignored ones), so every stray file there, such as notes, a patch file or a copied certificate, is
        checked against the allowed paths of the level and fails judge.paths. Commit the change and give the
        commit or branch as candidate, or keep the tree to the files of the change."""
        from ..harness.gate_pipeline import SCOPES

        if SCOPES.index(scope) > self.level:
            raise ValueError(f"this session's scope is {SCOPES[self.level]}; scope {scope} is not open")
        words = ["gate", "--scope", scope]
        if judge:
            words += ["--judge", judge]
        if seed is not None:
            words += ["--seed", str(seed)]
        if suite_run:
            words += ["--suite-run", str(self._suite_dir(suite_run))]
        if candidate:
            words += [candidate]
        return self._stage("gate", words, {"scope": scope, "candidate": candidate, "judge": judge, "seed": seed,
                                           "suite_run": suite_run}, wait_seconds)

    def _suite_dir(self, path: str) -> Path:
        """A full-suite run directory: inside the root, or inside the job folders (an operator_gate job's suite/)."""
        p = Path(path)
        if not p.is_absolute():
            cand = [self.root / p, self.jobs.workdir / p]
            p = next((c for c in cand if c.exists()), cand[0])
        p = p.resolve()
        work = self.jobs.workdir.resolve()
        if not (p == self.root or self.root in p.parents or work in p.parents):
            raise ValueError(f"{path} is neither inside the root folder nor in the job folders")
        if not (p / "pytest.txt").exists():
            raise FileNotFoundError(f"{path} holds no full-suite run (pytest.txt)")
        return p

    def case_new(self, anchor: Annotated[str, Field(description="the catalogue id the variant starts from",
                                                    pattern=r"^[a-z0-9][a-z0-9\-]*$", max_length=128)],
                 name: Annotated[str, Field(description="name of the variant: the file is cases/<name>/case.toml",
                                            pattern=NAME.pattern)]) -> dict:
        """Write a new case specification ``cases/<name>/case.toml`` from the anchor's knobs, each at its default
        (``fluidcraft case new``; an existing file is not overwritten). Edit the knob values, then use the file as
        ``spec`` of score, certify, envelope and geometry_check."""
        if not commands.has("case_new"):
            return commands.unavailable("case_new")
        path = self._path(f"cases/{name}/case.toml", must_exist=False)
        out = self._stage("case_new", ["case", "new", anchor, self._rel(path)], {"anchor": anchor, "name": name}, 120)
        if out.get("status") == "finished" and path.exists():
            out["written"] = self._rel(path)
            out["content"] = path.read_text(encoding="utf-8")
            out.pop("stdout_tail", None)
        return out

    def geometry_check(self, spec: Annotated[str, Field(description="the case specification (case.toml) whose "
                                                                    "geometry program is checked",
                                                        min_length=1, max_length=512)],
                       quick: Annotated[bool, Field(description="check on the quick grid (seconds)")] = True,
                       bitwise: Annotated[bool, Field(description="also prove that the default geometry gives the "
                                                                  "same field bit for bit (up to a minute)")] = False,
                       wait_seconds: Wait = 60) -> dict:
        """The geometry gates of a case specification (``fluidcraft geometry check``): trace, Eikonal residual,
        normals, thickness, clearance, closure."""
        if not commands.has("geometry_check"):
            return commands.unavailable("geometry_check")
        words = ["geometry", "check", self._rel(self._path(spec))] + (["--quick"] if quick else [])
        words += [] if bitwise else ["--no-bitwise"]
        return self._stage("geometry_check", words, {"spec": spec, "quick": quick, "bitwise": bitwise},
                           wait_seconds)

    def compose_check(self, composition: Annotated[str, Field(description="the composition file (compose.toml)",
                                                              min_length=1, max_length=512)],
                      wait_seconds: Wait = 60) -> dict:
        """Static check of a composition: modules against the slots of the recipe (``fluidcraft compose
        check``); the recipe part needs the CUDA layer."""
        if not commands.has("compose_check"):
            return commands.unavailable("compose_check")
        return self._stage("compose_check", ["compose", "check", self._rel(self._path(composition))],
                           {"composition": composition}, wait_seconds)

    def compose_gate(self, composition: Annotated[str, Field(description="the composition file (compose.toml)",
                                                             min_length=1, max_length=512)],
                     steps: Annotated[Optional[int], Field(description="lockstep steps", ge=1, le=10_000)] = None,
                     seed: Annotated[Optional[int], Field(description="seed of the random start state", ge=0)] = None,
                     judge: Annotated[Optional[str], Field(description="the commit the changed files are compared "
                                                                       "with (compose.isolation); omit for the "
                                                                       "command's default", max_length=128,
                                                           pattern=REV)] = None,
                     regress: Annotated[bool, Field(description="also run the affected tests and catalogue entries "
                                                                "(regress.affected)")] = False,
                     wait_seconds: Wait = 60) -> dict:
        """The level-2 gate of a composition: device against reference layer in lockstep, repeat, invariants,
        isolation against the judge commit and, with regress, the affected tests and catalogue entries
        (``fluidcraft compose gate``; needs the CUDA layer)."""
        if not commands.has("compose_gate"):
            return commands.unavailable("compose_gate")
        words = ["compose", "gate", self._rel(self._path(composition))]
        if steps is not None:
            words += ["--steps", str(steps)]
        if seed is not None:
            words += ["--seed", str(seed)]
        if judge:
            words += ["--judge-commit", judge]
        if regress:
            words += ["--regress"]
        return self._stage("compose_gate", words, {"composition": composition, "steps": steps, "seed": seed,
                                                   "judge": judge, "regress": regress}, wait_seconds)

    def operator_slots(self) -> dict:
        """The operator slots of the reference layer and the CUDA layer, with their tests (``fluidcraft operator
        slots``)."""
        return self._stage("operator_slots", ["operator", "slots"], {}, 60)

    def operator_init(self, name: Annotated[str, Field(description="name of the change (folder cases/<name>/)",
                                                       pattern=NAME.pattern)],
                      slot: Annotated[str, Field(description="the slot the option fills (operator_slots lists "
                                                             "them)", pattern=NAME.pattern)],
                      option: Annotated[str, Field(description="name of the new option", pattern=NAME.pattern)],
                      draft: Annotated[bool, Field(description="write the criteria as a draft (frozen later); "
                                                               "without it they are frozen at once")] = True) -> dict:
        """Write the criteria files of an operator change from the slot's template (``fluidcraft operator
        init``); frozen criteria cannot be changed afterwards without a sign-off."""
        words = ["operator", "init", name, "--slot", slot, "--option", option] + (["--draft"] if draft else [])
        return self._stage("operator_init", words, {"name": name, "slot": slot, "option": option, "draft": draft},
                           60)

    def operator_gate(self, name: Annotated[str, Field(description="name of the change (folder cases/<name>/)",
                                                       pattern=NAME.pattern)],
                      gates: Annotated[Optional[list[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.]*$")]]], Field(
                          description="only these gates, in pipeline order (for example ['criteria.frozen', "
                                      "'ref.order'])")] = None,
                      suite_run: Annotated[Optional[str], Field(description="folder of a full-suite run with the "
                                                                            "option off (for option.off)",
                                                                max_length=512)] = None,
                      regress: Annotated[Optional[Literal["all", "quick", "full"]], Field(
                          description="regress.catalogue: both halves, the quick runs only, or the stored full-size "
                                      "reports only; omit for the command's default (all)")] = None,
                      run_suite: Annotated[bool, Field(description="option.off: run the full test suite here, "
                                                                   "sharded over the GPUs present (hours: plan "
                                                                   "gives the estimate); its run directory is "
                                                                   "suite/ in the job's folder, to give to gate "
                                                                   "level 3 as suite_run")] = False,
                      wait_seconds: Wait = 60) -> dict:
        """The level-3 gates of an operator change in pipeline order (``fluidcraft operator gate``). Exit code 0
        pass, 1 fail, 2 incomplete."""
        if not commands.has("operator_gate"):
            return commands.unavailable("operator_gate")
        words = ["operator", "gate", name] + (["--stages", ",".join(gates)] if gates else [])
        if suite_run:
            words += ["--suite-run", str(self._suite_dir(suite_run))]
        if regress:
            words += ["--regress", regress]
        if run_suite and suite_run is None:
            words += ["--run-suite", "--suite-dir", f"{JOB_FOLDER}/suite"]
        return self._stage("operator_gate", words, {"name": name, "gates": gates, "suite_run": suite_run,
                                                    "regress": regress, "run_suite": run_suite}, wait_seconds)

    def operator_freeze(self, name: Annotated[str, Field(description="name of the change (folder cases/<name>/)",
                                                         pattern=NAME.pattern)]) -> dict:
        """Freeze draft criteria (``fluidcraft operator freeze``): their hash is recorded and later gates compare
        against it."""
        return self._stage("operator_freeze", ["operator", "freeze", name], {"name": name}, 60)


def describe(level: int = 3) -> list[dict]:
    """Name, level and first docstring line of every tool up to ``level`` (for docs and tests)."""
    out = []
    for name, lvl in TOOL_LEVELS.items():
        if lvl <= level:
            doc = (getattr(Toolbox, name).__doc__ or "").strip().split("\n\n")[0]
            out.append({"name": name, "level": lvl, "about": " ".join(doc.split())})
    return out

