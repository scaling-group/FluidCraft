"""Live frames (fluidcraft.frames): the PNG encoder, the index, the switch, and frames of a short 2D run."""

import json
import struct
import zlib

import numpy as np
import pytest

from fluidcraft import frames
from fluidcraft.harness import knobs


def _read_png(data: bytes):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks.setdefault(kind, b"")
        chunks[kind] += body
        pos += 12 + n
    w, h, depth, ctype = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    raw = zlib.decompress(chunks[b"IDAT"])
    assert (depth, ctype) == (8, 2) and len(raw) == h * (1 + 3 * w)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, 1 + 3 * w)
    assert np.all(rows[:, 0] == 0)
    return rows[:, 1:].reshape(h, w, 3)


def test_png_encoder_writes_a_valid_png():
    rgb = np.zeros((6, 4, 3), dtype=np.uint8)
    rgb[2, 1] = (255, 10, 20)
    back = _read_png(frames.png_bytes(rgb))
    assert np.array_equal(back, rgb)


def test_picture_orientation_mask_and_strip():
    v = np.zeros((8, 4))
    v[0, 3] = 1.0                                   # x = 0, y = top
    mask = np.zeros_like(v, dtype=bool)
    mask[7, 0] = True                               # x = right, y = bottom
    img = frames.picture(v, mask, -1.0, 1.0, "diverging")
    width, height = frames.output_size(8, 4)
    assert (width, height) == (frames.MIN_SIDE, frames.MIN_SIDE // 2)
    assert img.shape == (height + 4 + frames.STRIP, width, 3)
    top_left = img[0, 0]
    assert top_left[0] > top_left[2]               # red: the positive value sits top left
    assert tuple(img[height - 1, width - 1]) == frames.GREY
    strip = img[-frames.STRIP // 2]
    assert strip[0, 2] > strip[0, 0] and strip[-1, 0] > strip[-1, 2]   # blue to red along the strip


def test_bilinear_upscaling_is_smooth():
    a = np.array([[0.0, 0.0], [1.0, 1.0]])         # x = 0: 0, x = 1: 1
    up = frames.bilinear(a, 8, 2)
    row = up[0]
    assert np.all(np.diff(row) >= 0) and row[0] == 0.0 and row[-1] == 1.0
    assert 0.0 < row[3] < 1.0                       # in between, not a step


def test_body_from_its_sdf_is_round_with_a_soft_edge():
    v = np.zeros((16, 16))
    extent = [0.0, 1.0, 0.0, 1.0]

    def circle(x, y):
        return np.hypot(x - 0.5, y - 0.5) - 0.25

    img = frames.picture(v, None, -1.0, 1.0, "diverging", extent, circle)
    side = frames.MIN_SIDE
    core = img[:side, :side]
    assert tuple(core[side // 2, side // 2]) == frames.GREY          # inside
    assert tuple(core[5, 5]) != frames.GREY                          # outside
    grey = np.all(core == np.asarray(frames.GREY, dtype=np.uint8), axis=-1)
    blank = np.all(core == core[5, 5], axis=-1)
    edge = ~grey & ~blank
    assert 0 < edge.sum() < 4 * np.pi * 0.25 * side                  # a band about one pixel wide
    area = grey.mean() + 0.5 * edge.mean()
    assert abs(area - np.pi * 0.25 ** 2) < 0.01                       # the disc, not cells
    broken = frames.picture(v, v > 2, -1.0, 1.0, "diverging", extent, lambda x, y: 1 / 0)
    assert broken.shape == img.shape                                  # a failing sdf falls back, never stops


def test_frames_index_is_written_whole(tmp_path):
    fr = frames.Frames(tmp_path, "vorticity", "test", vrange=(-1, 1), every=0.0, seconds=0.0)
    for i in range(3):
        assert fr.due(i / 2, last=i == 2)
        fr.add(np.random.default_rng(i).normal(size=(20, 10)), t=0.1 * i, step=i, frac=i / 2)
    out = fr.close(film=False)
    assert out["frames"] == 3
    index = json.loads((tmp_path / "frames.json").read_text())
    assert [e["i"] for e in index] == [0, 1, 2]
    assert all((tmp_path / e["png"]).exists() and (tmp_path / e["png"].replace(".png", ".npz")).exists()
               for e in index)
    assert {e["vmin"] for e in index} == {-1.0} and {e["vmax"] for e in index} == {1.0}
    assert not list(tmp_path.glob("*.tmp"))


def test_scale_is_held_from_the_first_frame_with_variation(tmp_path):
    fr = frames.Frames(tmp_path, "speed", "test", cmap="sequential", every=0.0, seconds=0.0)
    fr.add(np.zeros((8, 8)), frac=0.0)                       # no variation yet
    fr.add(np.linspace(0, 1, 64).reshape(8, 8), frac=0.5)
    fr.add(np.linspace(0, 5, 64).reshape(8, 8), frac=1.0)    # larger values are clipped, not rescaled
    fr.close(film=False)
    index = json.loads((tmp_path / "frames.json").read_text())
    assert index[1]["vmin"] == index[2]["vmin"] and index[1]["vmax"] == index[2]["vmax"] < 1.2


def test_groups_are_listed_in_the_parent_index(tmp_path):
    for g in ("d16", "d24"):
        fr = frames.Frames(tmp_path / g, "vorticity", g, vrange=(-1, 1), every=0.0, seconds=0.0, group=g)
        fr.add(np.ones((4, 4)), frac=1.0)
        fr.close(film=False)
    index = json.loads((tmp_path / "frames.json").read_text())
    assert [e["png"] for e in index] == ["d16/frame_0000.png", "d24/frame_0000.png"]
    assert all((tmp_path / e["png"]).exists() for e in index)


def test_pacing_by_fraction_and_wall_time(tmp_path):
    fr = frames.Frames(tmp_path, "v", "t", vrange=(-1, 1), every=0.25, seconds=0.0)
    taken = []
    for k in range(1, 21):
        if fr.due(k / 20, last=k == 20):
            fr.add(np.ones((4, 4)), frac=k / 20)
            taken.append(k)
    fr.close(film=False)
    assert taken == [1, 6, 11, 16, 20]
    slow = frames.Frames(tmp_path / "s", "v", "t", vrange=(-1, 1), every=0.0, seconds=3600.0)
    assert slow.due(0.0)
    slow.add(np.ones((4, 4)), frac=0.0)
    assert not slow.due(0.5) and slow.due(1.0, last=True)
    slow.close(film=False)


def test_off_without_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv(frames.ENV_DIR, raising=False)
    assert not frames.enabled()
    assert frames.Frames.from_env("v", "t") is None
    assert set(frames.ENV_NAMES) <= set(knobs.PROCESS_ENV)


def test_vorticity_of_a_rotation():
    h = 0.1
    x = (np.arange(10)[:, None] + 0.0) * h          # u_x on the lower x-faces, u_y on the lower y-faces
    y = (np.arange(10)[None, :] + 0.0) * h
    ux = -(y + 0.5 * h) * np.ones_like(x)
    uy = (x + 0.5 * h) * np.ones_like(y)
    w = frames.vorticity_2d(ux, uy, h)
    assert np.allclose(w, 2.0)


@pytest.mark.parametrize("every", [0.2])
def test_a_short_cylinder_run_writes_its_frames(monkeypatch, tmp_path, every):
    from fluidcraft.cases.bodies import cylinder_re100_2d

    monkeypatch.setenv(frames.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(frames.ENV_EVERY, str(every))
    monkeypatch.setenv(frames.ENV_SECONDS, "0")
    setup = cylinder_re100_2d.configure("fixed", 4, lu=4.0, ld=8.0, height=8.0)
    plain = cylinder_re100_2d.simulate(setup, t_fixed=2.0, t_free=0.0, chunk=4, snapshot=False, name="b18")
    index = json.loads((tmp_path / "frames.json").read_text())
    assert 1 / every - 1 <= len(index) <= 1 / every + 2          # at most one frame per chunk
    assert index[-1]["frac"] == pytest.approx(1.0)
    for e in index:
        _read_png((tmp_path / e["png"]).read_bytes())
    monkeypatch.delenv(frames.ENV_DIR)
    again = cylinder_re100_2d.simulate(setup, t_fixed=2.0, t_free=0.0, chunk=4, snapshot=False, name="b18")
    assert again["state_sha256"] == plain["state_sha256"]          # frames never change the run


def test_frame_interval_in_time_units(monkeypatch, tmp_path):
    monkeypatch.setenv(frames.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(frames.ENV_FRAME_DT, "0.5")
    monkeypatch.delenv(frames.ENV_SECONDS, raising=False)
    fr = frames.Frames.from_env("v", "t", vrange=(-1, 1))
    assert fr.frame_dt == 0.5 and fr.seconds == 0.0          # no wall-clock floor unless it is asked for
    taken = []
    for k in range(1, 41):                                     # chunks of 0.1 time units, 4 time units in all
        t = 0.1 * k
        if fr.due(k / 40, last=k == 40, t=t):
            fr.add(np.ones((4, 4)), t=t, frac=k / 40)
            taken.append(round(t, 6))
    fr.close(film=False)
    assert taken == [0.1, 0.6, 1.1, 1.6, 2.1, 2.6, 3.1, 3.6, 4.0]
    index = json.loads((tmp_path / "frames.json").read_text())
    assert {e["dt_out"] for e in index} == {0.5}
    monkeypatch.setenv(frames.ENV_SECONDS, "7")
    assert frames.Frames.from_env("v", "t").seconds == 7.0     # the floor stays available as a safety option
    monkeypatch.delenv(frames.ENV_FRAME_DT)
    paced = frames.Frames.from_env("v", "t", sub="g")
    paced.duration = 20.0
    assert paced.frame_dt is None and paced.dt_out == pytest.approx(0.05 * 20.0)
    paced.close(film=False)


def test_history_interval_and_dt_out(monkeypatch, tmp_path):
    monkeypatch.setenv(frames.ENV_HISTORY_DT, "0.2")
    assert frames.history_dt() == 0.2
    monkeypatch.setenv(frames.ENV_HISTORY_DT, "not a number")
    assert frames.history_dt() == frames.HISTORY_DT
    fr = frames.Frames(tmp_path, "v", "t", vrange=(-1, 1))
    fr.history_dt = 0.2
    for k in range(5):
        fr.record(0.2 * k, C_D=1.0 + k, C_L=-k)
    fr.close(film=False)
    series = json.loads((tmp_path / "history.json").read_text())["series"]
    assert series[0]["dt_out"] == 0.2 and series[0]["t"] == [0.0, 0.2, 0.4, 0.6000000000000001, 0.8]
    assert {frames.ENV_FRAME_DT, frames.ENV_HISTORY_DT} <= set(knobs.PROCESS_ENV)
