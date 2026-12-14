"""The setup preview (``fluidcraft preview``, the tool ``preview``) and the run page's Setup and Live picture
sections: sane numbers and pictures for a catalogue case, a case.toml with its own body length and a composition;
no CUDA layer imported; the page's sections from fixtures, escaped."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from fluidcraft.agent import run_page
from fluidcraft.harness import preview

REPO = Path(__file__).resolve().parents[2]
SPHERE115 = REPO / "tests" / "suite" / "data" / "sphere-115.toml"
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def sphere(tmp_path_factory):
    out = tmp_path_factory.mktemp("sphere")
    return out, preview.preview("sphere-re100-3d", out, REPO)


def _png_size(p: Path):
    data = p.read_bytes()
    assert data[:8] == PNG
    import struct

    return struct.unpack(">II", data[16:24])


def test_the_catalogue_sphere(sphere):
    out, s = sphere
    assert s["case"] == "sphere_3d.run" and s["kind"] == "case"
    size = s["box"]["size"]
    assert size[0] > 2 * size[1] and abs(size[1] - size[2]) < 1e-9                  # a long channel, square
    lo, hi = np.array(s["body"]["bbox_lo"]), np.array(s["body"]["bbox_hi"])
    assert np.all(np.abs((hi - lo) - 1.0) < 0.15)                                    # the unit sphere
    assert s["faces"]["x-"] == "inflow" and s["faces"]["x+"] == "outflow" and s["faces"]["y+"] == "slip"
    assert [g["name"] for g in s["grids"]] == ["d8", "d16", "d24", "d32"]
    assert all(g["count"] == int(np.prod(g["cells"])) for g in s["grids"])
    assert [g["cells_per_length"] for g in s["grids"]] == [8.0, 16.0, 24.0, 32.0]
    for f in ("slice_xy.png", "slice_xz.png", "slice_yz.png"):
        w, h = _png_size(out / f)
        assert 400 < w < 2000 and 200 < h < 2000
    body = json.loads((out / "body_points.json").read_text(encoding="utf-8"))
    pts, nrm = np.array(body["points"]), np.array(body["normals"])
    assert len(pts) > 200 and nrm.shape == pts.shape and body["inflow"] == ["x"]
    r = pts - np.array(s["body"]["centre"])
    assert 0.35 < np.linalg.norm(r, axis=1).min() and np.linalg.norm(r, axis=1).max() < 0.65   # on the surface
    cos = np.sum(r * nrm, axis=1) / np.linalg.norm(r, axis=1)
    assert np.median(cos) > 0.9                                                       # outward normals
    assert all(set(x) >= {"file", "title", "faces", "caption"} for x in s["slices"])
    assert s["seconds"] < 30


def test_a_case_toml_with_the_body_as_length(tmp_path):
    s = preview.preview(str(SPHERE115), tmp_path, REPO)
    assert s["body"]["reference_length"] == pytest.approx(1.15)
    assert s["box"]["size"][0] == pytest.approx(15.875 * 1.15)                      # the box scales with the body
    assert s["knobs"]["reference_length"] == "body" and s["re"] == pytest.approx(100.0)
    assert [r["label"] for r in s["runs"]] == ["d 16, shift", "d 24, shift", "d 32, shift"]
    assert s["plan"]["total"]["estimate_s"] > 0 and "min" in s["plan"]["message"]
    assert all(m["needs_gb"] > 0 for m in s["memory"])


def test_a_composition(tmp_path):
    s = preview.preview("cases/compose-cylinder-heat/compose.toml", tmp_path, REPO)
    assert s["kind"] == "composition" and s["box"]["size"] == [1.0, 1.0, 1.0]
    assert s["faces"]["y-"].startswith("wall, heated") and s["faces"]["y+"].startswith("wall, cooled")
    assert s["faces"]["x-"] == "wall, insulated" and s["gravity"] == [0.0, -1.0, 0.0]
    lo, hi = s["body"]["bbox_lo"], s["body"]["bbox_hi"]
    assert hi[0] - lo[0] == pytest.approx(0.3, abs=0.05) and hi[2] - lo[2] == pytest.approx(1.0, abs=0.05)
    assert len(s["slices"]) == 3 and (tmp_path / "slice_xy.png").exists()


def test_the_preview_never_loads_the_cuda_layer(tmp_path):
    code = ("import sys, jax; jax.config.update('jax_enable_x64', True)\n"
            "from fluidcraft.harness import preview\n"
            f"preview.preview({str(SPHERE115)!r}, {str(tmp_path)!r}, {str(REPO)!r})\n"
            "print(sorted(m for m in sys.modules if m.startswith(('fluidcraft.cuda', '_fluidcraft'))))\n")
    env = {**__import__("os").environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(REPO / "src")}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip().splitlines()[-1] == "[]"


# ------------------------------------------------------------------------------------------- the run page

def _workdir(tmp, src: Path, frames: bool, hostile: bool = False):
    w = tmp / "jobs"
    (w / "previews").mkdir(parents=True)
    shutil.copytree(src, w / "previews" / "0001")
    shutil.copytree(src, w / "previews" / "0002")
    (w / "previews" / "latest.json").write_text(json.dumps({"n": 2, "target": "sphere-re100-3d", "time": time.time()}),
                                                encoding="utf-8")
    if frames:
        d = w / "job-0001-certify"
        (d / "frames").mkdir(parents=True)
        (d / "job.json").write_text(json.dumps({"id": d.name, "tool": "certify", "command": "fluidcraft certify",
                                                "status": "running", "started": time.time() + 5}), encoding="utf-8")
        items = []
        for i in range(5):                       # two grids, each in its own folder (d16: 3 frames, d24: 2)
            group = "d16" if i < 3 else "d24"
            (d / "frames" / group).mkdir(exist_ok=True)
            name = f"frame_{i:04d}.png" if not hostile else f"frame_{i:04d}'onerror='window.HIT=1'.png"
            shutil.copy(src / "slice_xy.png", d / "frames" / group / name)
            items.append({"i": i, "t": 0.5 * i, "step": 10 * i, "frac": 0.25 * (i + 1), "wall_s": 3.0 * i,
                          "field": "speed" if not hostile else "<script>window.HIT=2</script>",
                          "label": "xy", "vmin": 0, "vmax": 1, "png": f"{group}/{name}", "group": group,
                          "extent": [0, 1, 0, 1]})
        shutil.copy(src / "slice_xy.png", d / "frames" / "d16" / "film.mp4")     # d16's film (bytes do not matter)
        items[2]["film"] = "d16/film.mp4"
        items.append({"i": 9, "png": "../../job.json", "group": "d24"})        # outside the frames folder: dropped
        (d / "frames" / "frames.json").write_text(json.dumps(items), encoding="utf-8")
    return w


def test_the_setup_and_frames_reach_the_page_state(sphere, tmp_path):
    out, _ = sphere
    w = _workdir(tmp_path, out, frames=True)
    s = run_page.state(w, REPO)
    su = s["setup"]
    assert su["n"] == 2 and su["case"] == "sphere_3d.run"
    assert [x["file"] for x in su["slices"]] == ["slice_xy.png", "slice_xz.png", "slice_yz.png"]
    assert su["slices"][0]["faces"] == {"left": "inflow", "right": "outflow", "bottom": "slip", "top": "slip"}
    assert "grid lines every" in su["slices"][0]["caption"] and su["slices"][0]["title"].startswith("xy slice at z")
    assert [h["n"] for h in su["history"]] == [1, 2]
    assert su["waiting"] is False                     # a run started after the preview
    fr = s["frames"]
    assert fr["job"] == "job-0001-certify" and fr["running"] and fr["newest"] == "d24"
    g = {x["name"]: x for x in fr["groups"]}
    assert [len(g["d16"]["frames"]), len(g["d24"]["frames"])] == [3, 2]
    assert g["d16"]["frames"][-1]["png"] == "frames/d16/frame_0002.png" and g["d16"]["film"] == "frames/d16/film.mp4"
    assert g["d24"]["film"] is None and g["d24"]["frames"][0]["extent"] == [0, 1, 0, 1]
    assert s["pictures"] == []                        # the frames are not repeated under Pictures
    (w / "job-0001-certify" / "job.json").unlink()
    shutil.rmtree(w / "job-0001-certify")
    assert run_page.state(w, REPO)["setup"]["waiting"] is True


def test_the_page_serves_the_preview_files_only(sphere, tmp_path):
    import http.client

    out, _ = sphere
    w = _workdir(tmp_path, out, frames=False)
    httpd, url = run_page.serve(w, REPO, 0, token="T0K")
    try:
        def get(path):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read()
        code, body = get("/preview/0002/slice_xy.png?token=T0K")
        assert code == 200 and body[:8] == PNG
        assert get("/preview/0002/body_points.json?token=T0K")[0] == 200
        assert get("/preview/0002/slice_xy.png")[0] == 403
        assert get("/preview/0002/../latest.json?token=T0K")[0] == 404
        assert get("/preview/x/slice_xy.png?token=T0K")[0] == 404
        code, page = get("/?token=T0K")
        assert b'id="setup"' in page and b'id="frames"' in page and b"Waiting for your OK" in page
    finally:
        httpd.shutdown()


def test_hostile_frame_names_and_fields_do_not_inject(sphere, tmp_path):
    from test_run_page import _browser

    out, _ = sphere
    w = _workdir(tmp_path, out, frames=True, hostile=True)
    browser = _browser()
    if browser is None:
        pytest.skip("no headless browser here")
    httpd, url = run_page.serve(w, REPO, 0)
    try:
        dom = subprocess.run([browser, "--headless=new", "--disable-gpu", "--virtual-time-budget=5000",
                              "--dump-dom", url], capture_output=True, text=True, timeout=120).stdout
    finally:
        httpd.shutdown()
    assert "job-0001-certify" in dom and "Live picture" in dom
    from html.parser import HTMLParser

    found = {"scripts": 0, "handlers": []}

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            found["scripts"] += tag == "script"
            found["handlers"] += [(tag, k) for k, _ in attrs if k.lower().startswith("on")]

    P().feed(dom)
    assert found["scripts"] == 1 and found["handlers"] == []


def test_a_long_estimate_lists_cheaper_choices(monkeypatch):
    from fluidcraft.harness import cost, plan

    monkeypatch.setattr(cost, "calibration_here", lambda path=None: {"ns_per_cell_step": 160.0})
    monkeypatch.setattr(cost, "calibration_h200", lambda: {"ns_per_cell_step": 10.0})
    p = plan.plan(1, spec_path=SPHERE115, tier={"tier": "B", "device": "x", "backend": "gpu", "device_layer": False})
    assert p["total"]["estimate_s"] > plan.LONG_S
    what = [c["what"] for c in p["cheaper"]]
    assert len(what) == 3 and what[0].startswith("the quick certificate only")
    assert "two coarsest grids" in what[1] and "server GPU" in what[2]
    assert all(c["estimate_s"] < p["total"]["estimate_s"] for c in p["cheaper"])
    assert "cheaper choices:" in p["message"]
    short = plan.plan(1, spec_path=SPHERE115, tier={"tier": "A", "device": "H200", "backend": "gpu",
                                                     "device_layer": True})
    assert short["cheaper"] == [] or short["total"]["estimate_s"] > plan.LONG_S


def test_the_first_look_is_planned_first_and_shown_as_no_result():
    from fluidcraft.harness import plan
    from fluidcraft.cases.flows import sphere_3d as b22

    runs = b22.look_runs({"d": (8,), "re": 100.0, "lateral": 6.0, "length": 16.0})
    assert runs[0]["cells"] == 126 * 46 * 46 and runs[0]["label"] == "first look, d 8"
    p = plan.plan(1, spec_path=SPHERE115, tier={"tier": "A", "device": "H200", "backend": "gpu", "device_layer": True})
    stages = [r["stage"] for r in p["stages"]]
    assert stages.index("first_look") < stages.index("certify_quick")
    assert plan.stage_of("look", ["look", "x"]) == "first_look"
    card = run_page.checks_of("job-0001-look", {"look": True, "t_end": 12.0, "passed": True, "rows": [{}]}, 1)
    assert card["verdict"] == "first look" and "not a result" in card["verdict_line"]
    assert "t = 12" in card["shows"] and card["rows"][0]["verdict"] == "pass"


ALLOC_NOISE = """E1208 23:02:59.241105    7416 cuda_executor.cc:1439] [0] Failed to allocate device memory of 4.27GiB (4589004800 bytes): RESOURCE_EXHAUSTED: : CUDA_ERROR_OUT_OF_MEMORY: out of memory
=== Source Location Trace: ===
external/xla+/xla/stream_executor/cuda/cuda_status.cc:45
external/xla+/xla/stream_executor/cuda/cuda_device_allocator.cc:242
external/xla+/xla/stream_executor/cuda/cuda_device_allocator.cc:510

first look (first look, d 8): d=8 Re=100 fixed:0.25 shift=0 t=5.00 steps=160 C_D=1.22377 9.2s; work 417/1000"""


def test_the_allocator_retry_is_one_plain_line():
    out = run_page.clean_log(ALLOC_NOISE)
    lines = out.splitlines()
    assert lines[0] == run_page.ALLOCATOR_LINE and len(lines) == 2 and lines[1].startswith("first look")
    assert run_page.clean_log("step 3/12") == "step 3/12"                     # nothing to filter: unchanged
    real = "Traceback (most recent call last):\nValueError: the grid does not fit"
    assert run_page.clean_log(real) == real                                   # a real error stays


def test_films_of_short_runs_last_seconds_and_play_everywhere(tmp_path, monkeypatch):
    from fluidcraft import frames

    assert [frames.film_fps(n) for n in (7, 20, 120, 0)] == [2, 5, 8, 8]
    for i in range(7):
        (tmp_path / f"frame_{i:04d}.png").write_bytes(PNG)
    seen = {}

    def fake_run(cmd, capture_output=True, timeout=None):
        seen["cmd"] = cmd
        (tmp_path / "film.mp4.tmp.mp4").write_bytes(b"x")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(frames, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(frames.subprocess, "run", fake_run)
    assert frames.make_film(tmp_path)["film"] == "film.mp4"
    cmd = " ".join(seen["cmd"])
    assert "-framerate 2 " in cmd and "libx264" in cmd and "yuv420p" in cmd and "+faststart" in cmd
    assert "scale=trunc(iw/2)*2:trunc(ih/2)*2" in cmd


def test_a_real_film_has_a_duration_in_a_headless_browser(tmp_path):
    """With an ffmpeg and a browser here: a film of seven frames loads with a duration above zero."""
    from fluidcraft import frames
    from test_run_page import _browser

    browser = _browser()
    if frames.ffmpeg() is None or browser is None:
        pytest.skip("no ffmpeg or no headless browser here")
    import http.server
    import threading

    rgb = np.zeros((131, 257, 3), dtype=np.uint8)                       # odd sizes on purpose
    for i in range(7):
        rgb[:, :, 0] = 30 * i
        (tmp_path / f"frame_{i:04d}.png").write_bytes(frames.png_bytes(rgb))
    assert frames.make_film(tmp_path)["film"] == "film.mp4"
    (tmp_path / "index.html").write_text(
        '<video id="v" muted src="film.mp4"></video><p id="out">none</p><script>const v=document.getElementById("v");'
        'v.addEventListener("loadedmetadata",()=>{document.getElementById("out").textContent="d="+v.duration;});'
        '</script>', encoding="utf-8")
    import functools

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        dom = subprocess.run([browser, "--headless=new", "--disable-gpu", "--virtual-time-budget=5000", "--dump-dom",
                              f"http://127.0.0.1:{httpd.server_address[1]}/index.html"], capture_output=True,
                             text=True, timeout=120).stdout
    finally:
        httpd.shutdown()
    import re

    m = re.search(r"d=([0-9.]+)", dom)
    assert m and float(m.group(1)) >= 3.0, dom[-500:]
