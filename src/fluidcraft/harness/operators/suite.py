"""The full test suite as a stage of the level-3 gate (``option.off``): run from the gate itself, sharded over the
GPUs present, with the judge's own collection as the baseline. Standard library only (pytest runs in children).

* Shards. The test files are split over ``gpus`` child processes (``CUDA_VISIBLE_DEVICES`` one GPU each), balanced
  by the per-file times of earlier runs (``suite_files`` of ``stage_timings.json``, then the files' sizes). Each
  shard writes its own output and JUnit file; the run directory then holds the joined ``pytest.txt`` (with one
  summary line and every ``SKIPPED`` line) and ``junit.xml``, as a suite job's run directory does, and
  ``summary.json`` with every shard's files and seconds (so ``fluidcraft plan`` learns them) and the code tree.
* Progress. While the shards run, a line ``suite: work k/1000`` (the shards' own percentages, weighted by their test
  counts) goes to standard error every 30 s; the tools' status page reads it.
* Baseline. Instead of a second full run on the judge commit, the judge's checkout is only collected
  (``pytest --collect-only``): every test the judge has must be present in the run, none may fail, and only new test
  files may add tests. What this does not see: a test of the judge that the change turns into a skip for a reason
  that names nothing of the change; the skip count must still equal the baseline's.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

PROGRESS_EVERY_S = 30.0


def gpu_ids() -> list[str]:
    """The GPUs this process may use: ``CUDA_VISIBLE_DEVICES`` when set, else ``nvidia-smi -L``; [] without any."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [str(i) for i, ln in enumerate(ln for ln in out.splitlines() if ln.startswith("GPU "))]


def test_files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in (Path(root) / "tests" / "suite").glob("test_*.py"))


def shards(files: list[str], n: int, weights: dict | None = None, root: Path | None = None) -> list[list[str]]:
    """``files`` in ``n`` groups of about equal weight (longest first onto the lightest group)."""
    known = sorted(float(v) for v in (weights or {}).values())
    typical = known[len(known) // 2] if known else None

    def w(f):
        if weights and f in weights:
            return float(weights[f])
        if typical is not None:                 # a file no earlier run timed: a typical file
            return typical
        try:
            return (Path(root) / f).stat().st_size / 1000.0 if root else 1.0
        except OSError:
            return 1.0

    groups, load = [[] for _ in range(max(1, n))], [0.0] * max(1, n)
    for f in sorted(files, key=w, reverse=True):
        i = load.index(min(load))
        groups[i].append(f)
        load[i] += w(f)
    return [sorted(g) for g in groups if g]


def _percent(path: Path) -> float:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0
    m = re.findall(r"\[\s*(\d+)%\]", text)
    return float(m[-1]) if m else 0.0


def _counts(text: str) -> dict:
    last = [ln for ln in text.splitlines() if re.search(r"\b(passed|failed|error)", ln) and " in " in ln]
    return {w: int(n) for n, w in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)",
                                             last[-1] if last else "")}


def collect(root: Path, files: list[str] | None = None, timeout: float = 3600) -> tuple[list[str] | None, str | None]:
    """The test ids pytest collects in ``root`` (``tests/suite/`` or ``files``), or (None, why) when the collection
    failed (an error while collecting, or nothing collected)."""
    args = files or ["tests/suite"]
    p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
                       cwd=root, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "PYTHONPATH": str(Path(root) / "src")})
    ids = [ln.strip() for ln in p.stdout.splitlines() if "::" in ln and not ln.startswith(" ")]
    errors = [ln.strip() for ln in p.stdout.splitlines() if ln.startswith(("ERROR ", "ERROR:"))]
    if p.returncode != 0 or errors or not ids:
        tail = (errors or [ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()][-3:])
        return None, f"pytest --collect-only exit {p.returncode}, {len(ids)} ids: {'; '.join(tail)[:500]}"
    return ids, None


def collect_judge(root: Path, judge: str, timeout: float = 3600) -> tuple[list[str] | None, str | None]:
    """The test ids of the judge commit ``judge`` (a temporary checkout of it), or (None, why)."""
    tmp = Path(tempfile.mkdtemp(prefix="fluidcraft-judge-collect-"))
    work = tmp / "tree"
    try:
        r = subprocess.run(["git", "-C", str(root), "worktree", "add", "--detach", str(work), judge],
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            return None, f"no checkout of {judge}: {r.stderr.strip()[-300:]}"
        return collect(work, timeout=timeout)
    finally:
        subprocess.run(["git", "-C", str(root), "worktree", "remove", "--force", str(work)], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def run(root: Path, out: Path, gpus: list[str] | None = None, weights: dict | None = None,
        timeout: float | None = None, code_tree: str | None = None) -> dict:
    """Run the suite of ``root`` in shards over ``gpus`` (default: every GPU present, else one shard on the CPU);
    returns the summary written to ``out/summary.json``."""
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gpus = gpu_ids() if gpus is None else list(gpus)
    files = test_files(root)
    groups = shards(files, len(gpus) or 1, weights, root)
    procs, t0 = [], time.time()
    (out / "start.json").write_text(json.dumps({"t": t0, "gpus": gpus, "shards": [len(g) for g in groups]}),
                                    encoding="utf-8")
    for i, group in enumerate(groups):
        env = dict(os.environ)
        # the code of this tree, not an installed copy from elsewhere (as collect() and the code hash see it)
        env["PYTHONPATH"] = os.pathsep.join([str(root / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH")
                                                                  else []))
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[i % len(gpus)]
        log = open(out / f"shard-{i}.txt", "w", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-m", "pytest", *group, "-q", "-p", "no:cacheprovider", "-rs",
                              f"--junitxml={out / f'junit-{i}.xml'}"], cwd=root, env=env, stdout=log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        procs.append({"p": p, "log": log, "files": group, "start": time.time(), "end": None})
    sizes = [len(g) for g in groups]
    last = t0
    while any(s["end"] is None for s in procs):
        time.sleep(1.0)
        for s in procs:
            if s["end"] is None and s["p"].poll() is not None:
                s["end"] = time.time()
                s["log"].close()
        if timeout is not None and time.time() - t0 > timeout:
            for s in procs:
                if s["end"] is None:
                    s["p"].kill()
            break
        if time.time() - last >= PROGRESS_EVERY_S:
            last = time.time()
            pct = sum(_percent(out / f"shard-{i}.txt") * n for i, n in enumerate(sizes)) / max(sum(sizes), 1)
            print(f"suite: {len(procs)} shard(s), work {round(10 * pct)}/1000", file=sys.stderr, flush=True)
    seconds = time.time() - t0
    # join: pytest.txt (the shards' outputs, every SKIPPED line, one summary line) and junit.xml
    texts = [(out / f"shard-{i}.txt").read_text(encoding="utf-8", errors="replace") for i in range(len(procs))]
    total = {}
    for t in texts:
        for k, v in _counts(t).items():
            total[k] = total.get(k, 0) + v
    summary_line = ", ".join(f"{v} {k}" for k, v in sorted(total.items())) + f" in {seconds:.2f}s"
    # the shards' outputs already hold their SKIPPED lines (-rs): each skip appears once, then one summary line
    (out / "pytest.txt").write_text("\n".join(texts) + f"\n===== {summary_line} =====\n", encoding="utf-8")
    suite = ET.Element("testsuites")
    for i in range(len(procs)):
        p = out / f"junit-{i}.xml"
        if p.exists():
            for ts in ET.parse(p).getroot().iter("testsuite"):
                suite.append(ts)
    ET.ElementTree(suite).write(out / "junit.xml", encoding="utf-8")
    summary = {"schema": "fluidcraft-suite/1", "seconds": round(seconds, 1), "gpus": gpus, "counts": total,
               "code_tree": code_tree, "timed_out": timeout is not None and seconds > timeout,
               "files": file_seconds(out),
               "shards": [{"files": s["files"], "seconds": round((s["end"] or time.time()) - s["start"], 1),
                           "exit_code": s["p"].returncode, "counts": _counts(texts[i])}
                          for i, s in enumerate(procs)]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def _module_depth(parts: list) -> int:
    """How many leading parts of a junit classname name the test file: three under ``tests/suite``
    (``tests.suite.test_x``), else two (``dev.tests.test_x``)."""
    return 3 if parts[:2] == ["tests", "suite"] else 2


def file_seconds(run_dir: Path) -> dict:
    """``{test file: seconds}`` from ``junit.xml`` of a run directory (the weights of the next run's shards)."""
    out = {}
    p = Path(run_dir) / "junit.xml"
    if not p.exists():
        return out
    for tc in ET.parse(p).getroot().iter("testcase"):
        parts = tc.get("classname", "").split(".")
        n = _module_depth(parts)
        if len(parts) < n:
            continue
        f = "/".join(parts[:n]) + ".py"
        try:
            out[f] = out.get(f, 0.0) + float(tc.get("time") or 0.0)
        except ValueError:
            pass
    return {k: round(v, 1) for k, v in sorted(out.items())}


def junit_ids(run_dir: Path) -> dict:
    """``{test id: outcome}`` (passed, skipped, failed) from ``junit.xml`` of a run directory."""
    out = {}
    for p in (Path(run_dir) / "junit.xml", Path(run_dir) / "src" / "junit.xml"):
        if not p.exists():
            continue
        for tc in ET.parse(p).getroot().iter("testcase"):
            cls, name = tc.get("classname", ""), tc.get("name", "")
            parts = cls.split(".")
            # pytest writes classname "tests.suite.test_x" (or "tests.suite.test_x.Class") and name "test_y[param]"
            n = _module_depth(parts)
            mod = "/".join(parts[:n]) + ".py" if len(parts) >= n else cls
            rest = "::".join(parts[n:] + [name])
            tid = f"{mod}::{rest}"
            outcome = ("failed" if tc.find("failure") is not None or tc.find("error") is not None
                       else "skipped" if tc.find("skipped") is not None else "passed")
            out[tid] = outcome
        break
    return out
