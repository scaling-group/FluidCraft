"""Geometry is code: the protocol, the shapes library, the gates and the bit-for-bit proofs."""

import json
import math
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft import geometry
from fluidcraft.geometry import case_geometry, bitwise, gates
from fluidcraft.geometry import cli as gcli

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="whole-case runs: XLA CPU compilation of these steps takes minutes")
NONCE = "5eed5eed"


# --------------------------------------------------------------------------- protocol

def test_library_programs_load_and_declare_what_they_need():
    assert set(geometry.library()) >= {"cylinder2d", "sphere3d", "naca4_2d", "egg_pillars3d"}
    for name in geometry.library():
        prog = geometry.load(name)
        assert prog.dim in (2, 3)
        p = prog.resolve()
        assert set(p) == set(prog.params)
        if prog.host:
            assert prog.differentiable == ()
        assert prog.box(p) is not None
        assert prog.volume(p) > 0.0


def test_parameters_are_checked():
    prog = geometry.load("cylinder2d")
    assert prog.resolve({"diameter": 2})["diameter"] == 2.0
    assert prog.resolve(frame={"centre": [1, 2]})["centre"] == (1.0, 2.0)
    with pytest.raises(ValueError, match="unknown parameter"):
        prog.resolve({"radius": 0.5})
    with pytest.raises(ValueError, match="below its minimum"):
        prog.resolve({"diameter": -1.0})
    with pytest.raises(ValueError, match="2 coordinates"):
        prog.resolve({"centre": (0.0, 0.0, 0.0)})
    with pytest.raises(ValueError, match="one of"):
        geometry.load("naca4_2d").resolve({"te": "round"})


def test_block_reader_and_description(tmp_path):
    block = {"program": "cylinder2d", "params": {"diameter": 1.5}, "differentiable": ["diameter"]}
    prog, p, diff = geometry.from_block(block, frame={"centre": (3.0, 4.0)})
    assert p == {"diameter": 1.5, "centre": (3.0, 4.0)} and diff == ("diameter",)
    info = geometry.describe(block, frame={"centre": (3.0, 4.0)})
    assert info["library"] and info["sha256"] == prog.sha256 and info["params"]["centre"] == [3.0, 4.0]
    with pytest.raises(ValueError, match="not declared DIFFERENTIABLE"):
        geometry.from_block({"program": "naca4_2d", "differentiable": ["chord"]})
    with pytest.raises(ValueError, match="unknown keys"):
        geometry.from_block({"program": "cylinder2d", "radius": 1.0})
    with pytest.raises(FileNotFoundError):
        geometry.from_block({"program": "teapot"})
    path = tmp_path / "geometry.py"
    path.write_text(_PROGRAM.format(body="return r - 0.5 * p['diameter'], (dx / rs, dy / rs)"), encoding="utf-8")
    prog, p, _ = geometry.from_block({"program": "geometry.py"}, base_dir=tmp_path)
    assert prog.path == path.resolve() and not info["host"]


def test_host_program_cannot_be_differentiable(tmp_path):
    path = tmp_path / "geometry.py"
    path.write_text(_PROGRAM.format(body="return r - 0.5 * p['diameter'], (dx / rs, dy / rs)")
                    + "\nHOST = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="HOST program"):
        geometry.load(path)


def test_namespace_follows_the_inputs():
    prog = geometry.load("cylinder2d")
    p = prog.resolve()
    x = (np.linspace(-1, 1, 5), np.zeros(5))
    assert isinstance(prog.sdf(x, p)[0], np.ndarray)
    d = jax.jit(lambda pts: prog.sdf(pts, p)[0])(tuple(jnp.asarray(c) for c in x))
    assert np.array_equal(np.asarray(d), np.abs(x[0]) - 0.5)


def test_gradient_of_the_immersion_with_respect_to_a_shape_parameter():
    """The fluid volume seen by BDIM, differentiated through bdim.measure with respect to the diameter."""
    from fluidcraft.ref import bdim
    from fluidcraft.ref.grid import Grid

    grid = Grid.bounded((48, 48), 0.125)
    prog = geometry.load("cylinder2d")

    def fluid(diameter):
        p = {"diameter": diameter, "centre": (3.0, 3.0)}
        sdf, vel = prog.bind(p)
        imm = bdim.measure(grid, sdf, vel)
        return jnp.sum(imm.mu0[0]) * grid.h ** 2

    g = jax.grad(fluid)(1.0)
    fd = (fluid(1.0 + 1e-5) - fluid(1.0 - 1e-5)) / 2e-5
    assert math.isfinite(float(g)) and abs(float(g) - float(fd)) < 1e-6 * abs(float(fd))
    assert abs(float(g) + math.pi * 1.0 / 2.0) < 0.02 * math.pi / 2.0      # d(area)/dD = pi D / 2


# --------------------------------------------------------------------------- bit-for-bit proofs

@pytest.mark.parametrize("case", ["schaefer_turek_2d.run", "oscillating_cylinder_2d.run", "sphere_3d.run", "naca0012_2d.run"])
def test_library_program_reproduces_the_case_bit_for_bit(case):
    proof = bitwise.prove(case, quick=True)
    assert proof["grids"] and proof["equal"], json.dumps(proof)[:2000]


def test_egg_pillars_reproduce_the_node_lattice_of_h11_bit_for_bit():
    proof = bitwise.prove("chip_micropillars_3d.run", quick=True)
    assert proof["equal"], json.dumps(proof)[:2000]


def test_the_comparison_sees_one_bit():
    a = np.linspace(0.0, 1.0, 101)
    b = a.copy()
    b[37] = np.nextafter(b[37], 2.0)
    r = bitwise._same(a, b)
    assert not r["equal"] and r["differing"] == 1
    assert bitwise._same(a, a.copy())["equal"]
    assert not bitwise._same(a, a.astype(np.float32))["equal"]
    assert bitwise._same(np.array([np.nan]), np.array([np.nan]))["equal"]


def test_a_program_with_other_arithmetic_is_caught(tmp_path, monkeypatch):
    """sqrt(dx^2 + dy^2) is not hypot: the proof on B2's grid must say so."""
    path = tmp_path / "cyl.py"
    src = (geometry.load("cylinder2d").path.read_text(encoding="utf-8")
           .replace("r = xp.hypot(dx, dy)", "r = xp.sqrt(dx * dx + dy * dy)"))
    path.write_text(src, encoding="utf-8")
    monkeypatch.setattr(case_geometry.ANCHORS["schaefer_turek_2d.run"], "program", str(path))
    proof = bitwise.prove("schaefer_turek_2d.run", quick=True)
    assert not proof["equal"]


# --------------------------------------------------------------------------- gates

_PROGRAM = """
import math
from fluidcraft.geometry import Param, namespace

DIM = 2
PARAMS = {{"diameter": Param(1.0, "float", min=0.0), "centre": Param((0.0, 0.0), "point")}}
DIFFERENTIABLE = ["diameter"]
LENGTH = "diameter"


def sdf(points, p):
    xp = namespace(points)
    c = p["centre"]
    dx, dy = points[0] - c[0], points[1] - c[1]
    r = xp.hypot(dx, dy)
    rs = xp.where(r > 0.0, r, 1.0)
    {body}


def BOX(p):
    r, c = 0.5 * p["diameter"], p["centre"]
    return (c[0] - r, c[1] - r), (c[0] + r, c[1] + r)


def VOLUME(p):
    return math.pi * 0.25 * p["diameter"] ** 2
"""


def _check(case, tmp_path, body=None, params=None, source=None, quick=True):
    if source is None and body is None:
        block = None if params is None else {"program": case_geometry.find(case).program, "params": params}
    else:
        path = tmp_path / "geometry.py"
        path.write_text(source if source is not None else _PROGRAM.format(body=body), encoding="utf-8")
        block = {"program": "geometry.py", "params": params or {}}
    out = gates.check(case, block, tmp_path, quick=quick, nonce=NONCE, bitwise=False)
    return out, {c["name"]: c for c in out["checks"]}


@pytest.mark.parametrize("case", ["oscillating_cylinder_2d.run", "naca0012_2d.run", "sphere_3d.run"])
def test_library_programs_pass_their_gates(case, tmp_path):
    out, rows = _check(case, tmp_path)
    assert out["verdict"] == "pass", json.dumps(out["checks"], indent=1)
    for name in ("geom.eikonal", "geom.normal", "geom.thickness", "geom.clearance", "geom.closed", "geom.volume"):
        assert rows[name]["verdict"] == "pass", name
    assert rows["geom.trace"]["verdict"] == ("n/a" if case == "naca0012_2d.run" else "pass")
    assert out["nonce"] == NONCE


def test_squared_distance_fails_the_eikonal_gate(tmp_path):
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, "return r * r - 0.25 * p['diameter'] ** 2, (dx / rs, dy / rs)")
    assert rows["geom.eikonal"]["verdict"] == "fail"


def test_inward_normal_fails_the_normal_gate(tmp_path):
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, "return r - 0.5 * p['diameter'], (-dx / rs, -dy / rs)")
    assert rows["geom.normal"]["verdict"] == "fail"
    assert rows["geom.closed"]["verdict"] == "fail"


def test_flipped_sign_fails_the_closed_gate(tmp_path):
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, "return 0.5 * p['diameter'] - r, (-dx / rs, -dy / rs)")
    assert rows["geom.closed"]["verdict"] == "fail"
    assert "x-" in rows["geom.closed"]["value"]["leaving_box"]


def test_wrong_volume_fails_the_volume_gate(tmp_path):
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, "return r - 0.45 * p['diameter'], (dx / rs, dy / rs)")
    assert rows["geom.volume"]["verdict"] == "fail"
    assert rows["geom.eikonal"]["verdict"] == "pass"


def test_large_body_fails_clearance_and_leaves_the_box(tmp_path):
    out, rows = _check("oscillating_cylinder_2d.run", tmp_path, params={"diameter": 7.0})
    assert rows["geom.clearance"]["verdict"] == "fail"
    out, rows = _check("oscillating_cylinder_2d.run", tmp_path, params={"diameter": 9.0})
    assert rows["geom.closed"]["verdict"] == "fail"


def test_a_thin_plate_fails_the_thickness_gate(tmp_path):
    plate = textwrap.dedent("""
        from fluidcraft.geometry import Param, namespace

        DIM = 2
        PARAMS = {"centre": Param((0.0, 0.0), "point"), "length": Param(1.0, "float", min=0.0),
                  "thickness": Param(0.05, "float", min=0.0)}
        LENGTH = "length"


        def sdf(points, p):
            xp = namespace(points)
            c = p["centre"]
            qx = xp.abs(points[0] - c[0]) - 0.5 * p["length"]
            qy = xp.abs(points[1] - c[1]) - 0.5 * p["thickness"]
            ox, oy = xp.maximum(qx, 0.0), xp.maximum(qy, 0.0)
            outside = xp.hypot(ox, oy)
            d = outside + xp.minimum(xp.maximum(qx, qy), 0.0)
            sx, sy = xp.sign(points[0] - c[0]), xp.sign(points[1] - c[1])
            safe = xp.where(outside > 0.0, outside, 1.0)
            inx = qx > qy
            nx = xp.where(outside > 0.0, sx * ox / safe, xp.where(inx, sx, 0.0))
            ny = xp.where(outside > 0.0, sy * oy / safe, xp.where(inx, 0.0, sy))
            return d, (nx, ny)


        def BOX(p):
            c = p["centre"]
            return ((c[0] - 0.5 * p["length"], c[1] - 0.5 * p["thickness"]),
                    (c[0] + 0.5 * p["length"], c[1] + 0.5 * p["thickness"]))


        def VOLUME(p):
            return p["length"] * p["thickness"]
        """)
    # B3's quick grid has h = 1/16: a plate 0.05 thick is 0.8 cells, one 0.5 thick is 8 cells
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, source=plate)
    assert rows["geom.thickness"]["verdict"] == "fail"
    assert rows["geom.thickness"]["value"]["thin_share"] > 0.8      # the two ends are thick along the plate
    assert rows["geom.volume"]["verdict"] == "pass"
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, source=plate, params={"thickness": 0.5})
    assert rows["geom.thickness"]["verdict"] == "pass"
    assert rows["geom.trace"]["verdict"] == "pass"


def test_python_branch_on_values_fails_the_trace_gate(tmp_path):
    body = ("if float(p['diameter']) > 0.0:\n        pass\n    d = r - 0.5 * p['diameter']\n"
            "    if bool((d > 100.0).any()):\n        d = d * 1.0\n    return d, (dx / rs, dy / rs)")
    _, rows = _check("oscillating_cylinder_2d.run", tmp_path, body)
    assert rows["geom.trace"]["verdict"] == "fail"


def test_a_thicker_airfoil_at_another_angle(tmp_path):
    out, rows = _check("naca0012_2d.run", tmp_path, params={"thickness": 0.18, "alpha_deg": 4.0})
    assert out["geometry"]["params"]["thickness"] == 0.18
    assert out["verdict"] == "pass", json.dumps(out["checks"], indent=1)
    exact = rows["geom.volume"]["value"]["exact"]
    assert abs(exact / 0.0817 - 1.5) < 0.01          # area grows with the thickness


# --------------------------------------------------------------------------- command line

def test_cli_check_of_a_case_toml(tmp_path, capsys):
    (tmp_path / "case.toml").write_text(textwrap.dedent("""
        [case]
        bench = "oscillating_cylinder_2d.run"
        level = 1

        [geometry]
        program = "geometry.py"
        params = { diameter = 1.05 }
        """), encoding="utf-8")
    (tmp_path / "geometry.py").write_text(_PROGRAM.format(body="return r - 0.5 * p['diameter'], (dx / rs, dy / rs)"),
                                          encoding="utf-8")
    code = gcli.main(["geometry", "check", str(tmp_path / "case.toml"), "--quick", "--no-bitwise",
                      "--nonce", NONCE])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["verdict"] == "pass"
    assert out["geometry"]["params"]["diameter"] == 1.05 and out["case"] == "oscillating_cylinder_2d.run"


def test_cli_show(capsys):
    assert gcli.main(["geometry", "show", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert "naca4_2d" in listing["library"] and listing["cases"]["sphere_3d.run"]["wired"]
    assert gcli.main(["geometry", "show", "sphere3d", "--case", "sphere-re100-3d", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["case"]["frame"]["centre"][0] == 4.0 and info["differentiable"] == ["diameter", "centre"]


def test_cli_entry_point_has_the_geometry_command(capsys):
    from fluidcraft import cli

    assert cli.main(["geometry", "show"]) == 0
    assert "sphere" in capsys.readouterr().out


# --------------------------------------------------------------------------- wired cases

@gpu_only
def test_sphere_case_reads_the_geometry_spec():
    from fluidcraft.cases.flows import sphere_3d

    plain = sphere_3d.simulate(4, 100, t_end=0.5)
    same = sphere_3d.simulate(4, 100, t_end=0.5, geometry={"program": "sphere3d"})
    assert same["state_sha256"] == plain["state_sha256"] and same["c_d"] == plain["c_d"]
    assert same["geometry"]["params"]["centre"] == list(sphere_3d.centre(sphere_3d.make_grid(4)))
    big = sphere_3d.simulate(4, 100, t_end=0.5, geometry={"program": "sphere3d", "params": {"diameter": 1.25}})
    assert big["finite"] and big["c_d"][-1] > plain["c_d"][-1]


@gpu_only
def test_airfoil_case_reads_the_geometry_spec():
    from fluidcraft.cases.flows import naca0012_2d

    plain = naca0012_2d.simulate(45, "sharp", t_end=1.0)
    same = naca0012_2d.simulate(45, "sharp", t_end=1.0, geometry={"program": "naca4_2d"})
    plain, stripped = bitwise._strip(plain), bitwise._strip(same)      # wall clocks and the geometry note dropped
    for key in ("history", "max_div", "units", "statistics"):
        assert stripped[key] == plain[key], key
    assert same["geometry"]["name"] == "naca4_2d"


@gpu_only
def test_channel_cylinder_case_reads_the_geometry_spec():
    from fluidcraft.cases.flows import schaefer_turek_2d

    plain = schaefer_turek_2d.simulate(-1, "2D-1", t_end=0.2)
    same = schaefer_turek_2d.simulate(-1, "2D-1", t_end=0.2, geometry={"program": "cylinder2d"})
    for key in ("c_d", "c_l", "delta_p", "cg_iterations"):
        assert np.array_equal(same[key], plain[key]), key
    assert same["max_div"] == plain["max_div"] and same["geometry"]["params"]["diameter"] == schaefer_turek_2d.DIAMETER
    big = schaefer_turek_2d.simulate(-1, "2D-1", t_end=0.2, geometry={"program": "cylinder2d", "params": {"diameter": 0.11}})
    assert big["finite"] and big["c_d"][-1] != plain["c_d"][-1]


@gpu_only
def test_oscillating_cylinder_case_reads_the_geometry_spec():
    from fluidcraft.cases.bodies import oscillating_cylinder_2d

    kw = dict(domain=7.75, periods=0)
    plain = oscillating_cylinder_2d.simulate("re100kc5", 16, **kw)
    same = oscillating_cylinder_2d.simulate("re100kc5", 16, geometry={"program": "cylinder2d"}, **kw)
    for key in ("impulse", "mass", "iterations"):
        assert np.array_equal(same["history"][key], plain["history"][key]), key
    assert same["max_div"] == plain["max_div"] and same["geometry"]["params"]["centre"] == plain["setup"]["centre"]
    big = oscillating_cylinder_2d.simulate("re100kc5", 16, geometry={"program": "cylinder2d", "params": {"diameter": 1.1}}, **kw)
    assert big["finite"] and not np.array_equal(big["history"]["impulse"], plain["history"]["impulse"])


def test_oscillating_cylinder_refuses_a_body_it_cannot_move():
    from fluidcraft.cases.bodies import oscillating_cylinder_2d

    with pytest.raises(ValueError, match="cannot be set"):
        oscillating_cylinder_2d.body_shape({"program": "cylinder2d", "params": {"centre": [1.0, 1.0]}}, (3.875, 3.875))
    with pytest.raises(ValueError, match="no 'centre'"):
        oscillating_cylinder_2d.body_shape({"program": "naca4_2d"}, (3.875, 3.875))
    sdf, info = oscillating_cylinder_2d.body_shape({"program": "cylinder2d"}, (3.875, 3.875))
    pts = (jnp.linspace(0.0, 7.75, 33), jnp.full(33, 3.0))
    xc = (jnp.asarray(3.5), jnp.asarray(3.875))
    for x, y in zip(jax.tree.leaves(jax.jit(sdf)(pts, xc)), jax.tree.leaves(jax.jit(oscillating_cylinder_2d.cylinder_sdf)(pts, xc))):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert info["params"]["centre"] == [3.875, 3.875]


def test_description_of_the_cylinder_cases():
    from fluidcraft.cases.flows import schaefer_turek_2d

    info = geometry.describe({"program": "cylinder2d", "params": {"diameter": 0.11}}, case="schaefer-turek-2d")
    assert info["params"]["centre"] == list(schaefer_turek_2d.CENTRE) and info["params"]["diameter"] == 0.11
    info = geometry.describe({"program": "cylinder2d"}, case="oscillating-cylinder-2d")
    assert info["params"]["diameter"] == 1.0


# --------------------------------------------------------------------------- harness tables

def test_judge_thresholds_equal_the_defaults():
    from pathlib import Path

    import fluidcraft

    table = Path(fluidcraft.__file__).parent / "harness" / "gates" / "geometry.json"
    doc = json.loads(table.read_text(encoding="utf-8"))
    for name, spec in doc["gates"].items():
        assert spec["threshold"] == gates.THRESHOLDS[name], name
    assert set(doc["gates"]) == set(gates.THRESHOLDS)


def test_catalogue_geometry_entries_have_anchors():
    from fluidcraft.harness import catalogue

    with_geometry = [e for e in catalogue.cases() if "geometry" in e]
    assert {e["id"] for e in with_geometry} >= {"sphere-re100-3d", "sphere-re300-3d", "naca0012-2d"}
    for e in with_geometry:
        anchor = case_geometry.find(e["bench_case"])
        assert anchor.wired and anchor.program == e["geometry"]["program"] and e["id"] in anchor.catalogue
        prog = geometry.load(anchor.program)
        assert set(e["geometry"]["frame"]) <= set(prog.params)


def test_check_toml_takes_the_judges_thresholds(tmp_path):
    (tmp_path / "case.toml").write_text('[case]\nbench = "oscillating_cylinder_2d.run"\n\n[geometry]\nprogram = "cylinder2d"\n',
                                        encoding="utf-8")
    out = gates.check_toml(tmp_path / "case.toml", quick=True, nonce=NONCE,
                           thresholds={"geom.volume": {"max_relative_error": 1e-9}})
    rows = {c["name"]: c for c in out["checks"]}
    assert rows["geom.volume"]["verdict"] == "fail" and rows["geom.eikonal"]["verdict"] == "pass"
    assert gates.THRESHOLDS["geom.volume"]["max_relative_error"] == 0.01         # restored
    (tmp_path / "plain.toml").write_text('[case]\nbench = "oscillating_cylinder_2d.run"\n', encoding="utf-8")
    assert "skipped" in gates.check_toml(tmp_path / "plain.toml", require_geometry=True)


def test_description_with_the_case_frame():
    info = geometry.describe({"program": "sphere3d", "params": {"diameter": 1.1}}, case="sphere-re100-3d")
    assert info["frame_grid"] == "d16" and info["params"]["diameter"] == 1.1
    assert info["params"]["centre"][0] == 4.0


def test_description_refuses_a_case_that_does_not_read_geometry():
    with pytest.raises(ValueError, match="does not read"):
        geometry.describe({"program": "egg_pillars3d"}, case="chip_micropillars_3d.run")
    with pytest.raises(ValueError, match="no geometry anchor"):
        geometry.describe({"program": "cylinder2d"}, case="taylor_green_abc.run")


def test_a_body_ten_percent_larger_keeps_its_clearance(tmp_path):
    _, rows = _check("sphere_3d.run", tmp_path, params={"diameter": 1.1})
    assert rows["geom.clearance"]["verdict"] == "pass"
    _, rows = _check("sphere_3d.run", tmp_path, params={"diameter": 1.3})
    assert rows["geom.clearance"]["verdict"] == "fail"
