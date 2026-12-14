"""The showcase launchers and their table scripts (examples/showcases/) without a GPU: argument handling, the recorded
settings in the dry runs, the extension check, the heart data checks and the chip table."""

from __future__ import annotations

import importlib.util
import json
import os
import zipfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(rel: str):
    path = os.path.join(ROOT, *rel.split("/"))
    spec = importlib.util.spec_from_file_location("showcase_" + rel.replace("/", "_").replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dry(rel: str, argv, capsys) -> str:
    rc = load(rel).main([*argv, "--dry-run"])
    assert rc == 0
    return capsys.readouterr().out


def test_heart_dry_run_has_the_recorded_settings(capsys, tmp_path):
    out = dry("examples/showcases/heart/run.py", ["--data", str(tmp_path / "MRI"), "--out", str(tmp_path / "o")], capsys)
    lines = [ln for ln in out.splitlines() if "fluidcraft.cases.bodies.left_heart_3d" in ln]
    assert len(lines) == 3                                            # G1, G2 first segment, G2 continuation
    for ln in lines:
        assert "run --step 2 --mitral funnel --re 4693" in ln and "--dense 1" in ln and "--cycles 8" in ln
        assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in ln
    assert "--level G1" in lines[0] and "--budget 25000" in lines[0]
    assert "--level G2" in lines[1] and "--budget 40000" in lines[1] and "--cg-accept" not in lines[1]
    assert "--cg-accept 100" in lines[2] and "checkpoint_last.npz" in lines[2]
    assert "table.py" in out and "G2a+" in out


def test_heart_quick_and_bad_data(capsys, tmp_path):
    out = dry("examples/showcases/heart/run.py", ["--data", str(tmp_path), "--out", str(tmp_path / "o"), "--quick"], capsys)
    assert "--level G1 --cycles 0.1" in out and "--dense" not in out
    with pytest.raises(SystemExit):
        load("examples/showcases/heart/run.py").main(["--data", str(tmp_path / "missing"), "--out", str(tmp_path / "o")])


def test_chip_dry_runs(capsys, tmp_path):
    out = dry("examples/showcases/chip/run.py", ["--out", str(tmp_path)], capsys)
    assert "FLUIDCRAFT_MICROPILLARS_GRIDS=1 FLUIDCRAFT_MICROPILLARS_ROWS=12 FLUIDCRAFT_MICROPILLARS_BUDGET=9000 FLUIDCRAFT_MICROPILLARS_FRAMES=1" in out
    assert "XLA_PYTHON_CLIENT_ALLOCATOR=platform" in out and "-m fluidcraft.cases.heat.chip_micropillars_3d run --out" in out
    out = dry("examples/showcases/chip/run.py", ["--out", str(tmp_path), "--grid", "refined"], capsys)
    assert "FLUIDCRAFT_MICROPILLARS_GRIDS=2" in out and "FLUIDCRAFT_MICROPILLARS_BUDGET=126000" in out
    out = dry("examples/showcases/chip/run.py", ["--out", str(tmp_path), "--rows", "24"], capsys)
    assert "FLUIDCRAFT_MICROPILLARS_ROWS=24" in out and "FLUIDCRAFT_MICROPILLARS_BUDGET=27000" in out
    out = dry("examples/showcases/chip/run.py", ["--out", str(tmp_path), "--quick"], capsys)
    assert "run --quick" in out
    with pytest.raises(SystemExit):
        load("examples/showcases/chip/run.py").main(["--out", str(tmp_path), "--grid", "refined", "--rows", "24", "--dry-run"])


def test_eel_dry_runs(capsys, tmp_path):
    out = dry("examples/showcases/fish/run_eel.py", ["--out", str(tmp_path)], capsys)
    assert out.count(":4x2x1:16") == 5 and "conv=quick" in out and ":float32:reuse:1e-8/" in out
    assert "FLUIDCRAFT_EEL_3D_BUDGET=5700" in out and "FLUIDCRAFT_EEL_3D_EVERY=2" in out
    out = dry("examples/showcases/fish/run_eel.py", ["--out", str(tmp_path), "--set", "256", "--gait", "carling"], capsys)
    assert "FLUIDCRAFT_EEL_3D_RUNS=carling:256:4x2x1:16/ax=-1.5/wx=0.5/ay=1.0/wy=0.5/conv=quick" in out
    assert "FLUIDCRAFT_EEL_3D_VIEW=-0.75:2.25/-0.6:0.6/-0.3:0.3" in out and "FLUIDCRAFT_EEL_3D_BUDGET" not in out
    assert "table_eel.py" in out
    with pytest.raises(SystemExit):
        load("examples/showcases/fish/run_eel.py").main(["--out", str(tmp_path), "--set", "256", "--dry-run"])


def test_tandem_dry_runs(capsys, tmp_path):
    out = dry("examples/showcases/fish/run_tandem.py", ["--out", str(tmp_path)], capsys)
    runs = [ln for ln in out.splitlines() if "fluidcraft.cases.bodies.eel_school_3d tandem_pair" in ln]
    assert len(runs) == 4
    for ln in runs:
        assert "FLUIDCRAFT_EEL_SCHOOL_TEND=20 FLUIDCRAFT_EEL_SCHOOL_FOLLOW=0 FLUIDCRAFT_EEL_SCHOOL_AY=2.0" in ln
    assert "FLUIDCRAFT_EEL_SCHOOL_RUNS=tandem2_y4:0/0 FLUIDCRAFT_EEL_SCHOOL_FRAMES=0.25 FLUIDCRAFT_EEL_SCHOOL_FRAMES_FROM=8" in runs[0]
    assert "FLUIDCRAFT_EEL_SCHOOL_RUNS=tandem2_y4:0/-0.5" in runs[1]
    assert "FLUIDCRAFT_EEL_SCHOOL_RES=64" in runs[2] and "FLUIDCRAFT_EEL_SCHOOL_FRAMES=0.125" in runs[2]
    assert "FLUIDCRAFT_EEL_SCHOOL_RUNS=single_y4 " in runs[3]
    assert "table_tandem.py" in out


def test_missing_extension_stops_before_running(monkeypatch, tmp_path, capsys):
    launch = load("examples/showcases/_launch.py")
    ran = []
    monkeypatch.setattr(launch, "check_extensions", lambda python, names: [f"{names[0]}: not found (hint)"])
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: ran.append(a))

    class Args:
        dry_run, no_check, out, python = False, False, str(tmp_path), "python"

    step = launch.Step("x", ["python", "-c", "pass"])
    assert launch.execute([step], Args, ("_fluidcraft_step3d",)) == 2
    assert ran == []
    assert "_fluidcraft_step3d: not found" in capsys.readouterr().err


def test_extension_check_agrees_with_status(monkeypatch):
    """The launchers' check (in a child Python) says what fluidcraft.status() says in this one."""
    import sys

    from fluidcraft import _status

    launch = load("examples/showcases/_launch.py")
    src = os.path.join(ROOT, "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    names = ["_fluidcraft_step3d", "_fluidcraft_poisson3d"]
    gaps = launch.check_extensions(sys.executable, names)
    here = [n for n in names if _status.extension_state(n)["state"] != "loaded"]
    assert [g.split(":")[0] for g in gaps] == here


def _fake_mri(root):
    tr = os.path.join(root, "MRI", "time-resolved")
    os.makedirs(tr)
    with open(os.path.join(tr, "timepoints.csv"), "w", encoding="utf-8-sig") as fh:
        fh.write("frame;time [ms]\n")
        for k in (1, 2, 3, 10):
            fh.write(f"{k};{k * 32.4:.1f}\n")
    for k in (1, 2, 3, 10):
        with open(os.path.join(tr, f"t{k}.stl"), "wb") as fh:
            fh.write(bytes([k]) * (100 + k))
    return os.path.join(root, "MRI")


def test_heart_fingerprint_matches_the_solver(tmp_path):
    """fetch_data.py's fingerprint is the one fluidcraft.cases.bodies.left_heart_3d records (case["sha"]) for the same folder."""
    fetch = load("examples/showcases/heart/fetch_data.py")
    from fluidcraft.cases.bodies import left_heart_3d

    mri = _fake_mri(str(tmp_path))
    tp = np.loadtxt(os.path.join(mri, "time-resolved", "timepoints.csv"), delimiter=";", skiprows=1,
                    encoding="utf-8-sig", ndmin=2)
    paths = [os.path.join(mri, "time-resolved", f"t{int(round(k))}.stl") for k in tp[:, 0]]
    assert fetch.frame_files(mri) == paths
    assert fetch.fingerprint(mri) == left_heart_3d._sha(paths)
    assert fetch.find_mri(str(tmp_path)) == mri


def test_heart_unpack_rejects_paths_outside(tmp_path):
    fetch = load("examples/showcases/heart/fetch_data.py")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(SystemExit):
        fetch.unpack(str(bad), str(tmp_path / "dest"))
    assert not (tmp_path / "escape.txt").exists()


def test_heart_fetch_dry_run(capsys, tmp_path):
    fetch = load("examples/showcases/heart/fetch_data.py")
    assert fetch.main(["--dest", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "28393495" in out and fetch.MD5 in out and "CC BY 4.0" in out
    assert os.listdir(tmp_path) == []


def test_h11_table(tmp_path, capsys):
    tool = load("examples/showcases/chip/table.py")

    def report(path, n, h, dp, mean, mx):
        run = {"n": n, "rows": 12, "h_um": h, "shape": [1, 1, 1], "done": True,
               "injected": {"rel": 0.0, "total_w": 8.45664},
               "final": {"dp_pa": dp, "face_mean": mean, "face_max": mx, "junction_max_estimate": mx + 9.29,
                         "out_bulk_rise": 3.02, "out_balance_rise": 3.02, "pumping_w_per_compartment": 0.3}}
        path.write_text(json.dumps({"case": "H11", "runs": [run]}))
        return str(path)

    a = report(tmp_path / "a.json", 1, 6.25, 54757.7, 13.471, 15.249)
    b = report(tmp_path / "b.json", 2, 3.125, 51145.2, 13.823, 15.319)
    assert tool.main([a, b, "--out", str(tmp_path / "t.json")]) == 0
    t = json.loads((tmp_path / "t.json").read_text())
    rel = t["H11-5"][0]["rel"]
    assert abs(rel["dp_pa"] - 0.0706) < 5e-4 and t["H11-5"][0]["met"] == {"dp_pa": False, "face_mean": True,
                                                                             "face_max": True}
    assert "+7.1% (missed)" in capsys.readouterr().out


def _fake_runner(results):
    """A stand-in for subprocess.run: records each command and plays ``results[i](argv)`` -> exit status."""
    calls = []

    class Done:
        def __init__(self, rc):
            self.returncode = rc

    def run(argv, **kw):
        calls.append(list(argv))
        return Done(results[len(calls) - 1](argv))

    return run, calls


def _arg_after(argv, flag):
    return argv[argv.index(flag) + 1]


def _heart_run(monkeypatch, tmp_path, first_segment):
    heart = load("examples/showcases/heart/run.py")
    monkeypatch.setattr(heart._launch, "check_extensions", lambda python, names: [])
    mri = _fake_mri(str(tmp_path))
    run, calls = _fake_runner([lambda argv: 0, first_segment, lambda argv: 0, lambda argv: 0])
    monkeypatch.setattr(heart._launch.subprocess, "run", run)
    rc = heart.main(["--data", mri, "--out", str(tmp_path / "o"), "--python", "python"])
    return rc, calls


def test_heart_g2_continues_after_the_guard_stop(monkeypatch, tmp_path):
    def stopped(argv):                                  # the recorded case: stopped by the CG guard, checkpoint left
        out = _arg_after(argv, "--out")
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "checkpoint_last.npz"), "w").close()
        with open(os.path.join(out, "lv2_G2.json"), "w") as fh:
            json.dump({"status": "stalled"}, fh)
        return 1

    rc, calls = _heart_run(monkeypatch, tmp_path, stopped)
    assert rc == 0 and len(calls) == 4
    assert "--cg-accept" in calls[2] and _arg_after(calls[2], "--resume").endswith("checkpoint_last.npz")
    runs = calls[3][calls[3].index("--runs") + 1:calls[3].index("--out")]
    assert runs == [str(tmp_path / "o" / "G1"), f"{tmp_path / 'o' / 'G2a'}+{tmp_path / 'o' / 'G2b'}"]


def test_heart_g2_finished_skips_the_continuation(monkeypatch, tmp_path):
    def done(argv):
        out = _arg_after(argv, "--out")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "lv2_G2.json"), "w") as fh:
            json.dump({"status": "done"}, fh)
        return 0

    rc, calls = _heart_run(monkeypatch, tmp_path, done)
    assert rc == 0 and len(calls) == 3                  # G1, G2a, the table
    assert calls[2][1].replace("\\", "/").endswith("heart/table.py")
    runs = calls[2][calls[2].index("--runs") + 1:calls[2].index("--out")]
    assert runs == [str(tmp_path / "o" / "G1"), str(tmp_path / "o" / "G2a")]


def test_heart_g2_failure_without_checkpoint_stops(monkeypatch, tmp_path):
    rc, calls = _heart_run(monkeypatch, tmp_path, lambda argv: 1)
    assert rc == 1 and len(calls) == 2


def test_eel_accepts_only_the_budget_stop(tmp_path):
    eel = load("examples/showcases/fish/run_eel.py")
    rep = tmp_path / "SWV.json"
    assert not eel.stopped_at_budget(str(rep))
    base = {"finite": True, "cg_below_maxiter": True, "extent_inside_window": True, "no_escape": True}
    rep.write_text(json.dumps({"checks": {**base, "all_complete": False}}))
    assert eel.stopped_at_budget(str(rep))
    rep.write_text(json.dumps({"checks": {**base, "finite": False, "all_complete": False}}))
    assert not eel.stopped_at_budget(str(rep))
    rep.write_text(json.dumps({"checks": {**base, "all_complete": True}}))
    assert not eel.stopped_at_budget(str(rep))
