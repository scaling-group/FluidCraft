"""fluidcraft.status(): the installation report (runs on the CPU; with the CUDA layer present it checks that the report
agrees with the package's own loaders)."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys

import jax
import pytest

import fluidcraft
from fluidcraft import _status

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The package module whose extension() loads each extension module (unchanged loaders, ImportError -> None).
LOADERS = {
    "_fluidcraft_kernels": "fluidcraft.cuda.kernels._ext",
    "_fluidcraft_step2d": "fluidcraft.cuda.step2d",
    "_fluidcraft_body2d": "fluidcraft.cuda.body2d",
    "_fluidcraft_poisson3d": "fluidcraft.cuda.poisson3d",
    "_fluidcraft_step3d": "fluidcraft.cuda.step3d",
}


def test_report_keys_and_jax(capsys):
    st = fluidcraft.status()
    text = capsys.readouterr().out
    assert st["jax"]["version"] == jax.__version__
    assert st["jax"]["backend"] == jax.default_backend()
    assert st["jax"]["x64"] is True                     # tests/suite/conftest.py turns float64 on
    assert st["reference_layer"]["ok"] is True
    assert set(st["extensions"]) == set(LOADERS)
    assert len(st["extensions"]) == 5
    assert f"JAX {jax.__version__}" in text and "CUDA extension modules" in text
    for name in LOADERS:
        assert name in text


def test_silent_and_formatted():
    st = fluidcraft.status(show=False)
    text = _status.format_report(st)
    assert text.startswith(f"fluidcraft {fluidcraft.__version__}")
    assert ("float64 on" in text) == st["jax"]["x64"]


@pytest.mark.parametrize("name", sorted(LOADERS))
def test_report_agrees_with_the_package_loaders(name):
    """A module the report calls loaded is exactly one the package's own loader returns (and the other way round)."""
    st = fluidcraft.status(show=False)
    loader = importlib.import_module(LOADERS[name])
    assert (st["extensions"][name]["state"] == "loaded") == (loader.extension() is not None)


def test_not_found_names_the_cmake_option():
    def importer(name):
        raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    e = _status.extension_state("_fluidcraft_step3d", importer)
    assert e["state"] == "not found"
    assert "FLUIDCRAFT_WITH_STEP3D=ON (on by default)" in e["hint"]
    assert "FLUIDCRAFT_WITH_POISSON3D=ON" in e["hint"]
    e = _status.extension_state("_fluidcraft_kernels", importer)
    assert "every configuration" in e["hint"]


def test_failed_load_keeps_the_error():
    def importer(name):
        raise ImportError("undefined symbol: _ZN2nb6detail")

    e = _status.extension_state("_fluidcraft_step3d", importer)
    assert e["state"] == "failed"
    assert "undefined symbol" in e["error"]

    def importer2(name):
        raise ModuleNotFoundError("No module named 'numpy.core._x'", name="numpy.core._x")

    e = _status.extension_state("_fluidcraft_step3d", importer2)
    assert e["state"] == "failed"                    # a dependency is missing, not the module itself


def test_loaded_module_reports_its_path():
    e = _status.extension_state("_fluidcraft_poisson3d", lambda name: importlib.import_module("json"))
    assert e["state"] == "loaded"
    assert e["path"].endswith("__init__.py")


def test_gpu_messages():
    none = _status.gpu_messages([], None, "cpu")
    assert len(none) == 1 and "reference layer" in none[0] and "sm_90" in none[0]
    a40 = [{"index": 0, "name": "NVIDIA A40", "compute_capability": "8.6"}]
    msg = _status.gpu_messages(a40, None, "gpu")
    assert len(msg) == 1
    assert _status.SM90_NOTE in msg[0]
    assert ("the CUDA layer is built for sm_90 and tested on H200; the JAX reference layer runs anywhere JAX runs"
            in msg[0])
    h200 = [{"index": 0, "name": "NVIDIA H200", "compute_capability": "9.0"}]
    assert _status.gpu_messages(h200, None, "gpu") == []
    smi_only = _status.gpu_messages([], a40, "cpu")
    assert any("JAX has no GPU backend" in m for m in smi_only)
    assert any(_status.SM90_NOTE in m for m in smi_only)


def test_nvidia_smi_parsing(monkeypatch):
    class Res:
        returncode = 0
        stdout = "0, NVIDIA H200, 9.0, 143771, 595.112.07\n1, NVIDIA A40, 8.6, 46068, 595.112.07\n"

    monkeypatch.setattr(shutil, "which", lambda exe: "/usr/bin/nvidia-smi")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    gpus = _status.nvidia_smi_gpus(lambda *a, **k: Res())
    assert [g["compute_capability"] for g in gpus] == ["9.0", "8.6"]
    assert gpus[0]["memory_mib"] == 143771
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    gpus = _status.nvidia_smi_gpus(lambda *a, **k: Res())
    assert [g["name"] for g in gpus] == ["NVIDIA A40"]


def test_cc_text():
    assert _status._cc_text("90") == "9.0"
    assert _status._cc_text("9.0") == "9.0"
    assert _status._cc_text(None) is None


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="cuda/install.sh is a bash script for Linux")
def test_install_script_dry_run():
    res = subprocess.run(["bash", os.path.join(ROOT, "cuda", "install.sh"), "--dry-run", "--python", sys.executable,
                          "--prefix", "/tmp/fluidcraft-ext-dry", "--build", "/tmp/fluidcraft-build-dry"],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "-DFLUIDCRAFT_EXTRA_DIRS=" in out                      # no further source folders by default
    assert "-DCMAKE_CUDA_ARCHITECTURES=90 " in out                 # the default architecture
    assert "--install /tmp/fluidcraft-build-dry --prefix /tmp/fluidcraft-ext-dry" in out
    assert "fluidcraft-ext.pth" in out
    assert not os.path.exists("/tmp/fluidcraft-ext-dry")


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="cuda/install.sh is a bash script for Linux")
def test_install_script_arch_option():
    res = subprocess.run(["bash", os.path.join(ROOT, "cuda", "install.sh"), "--dry-run", "--python", sys.executable,
                          "--arch", "86;120", "--prefix", "/tmp/fluidcraft-ext-dry", "--build", "/tmp/fluidcraft-build-dry"],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert "-DCMAKE_CUDA_ARCHITECTURES=86\\;120" in res.stdout     # printf %q quotes the list separator


def test_cmake_default_architecture_is_sm90():
    text = open(os.path.join(ROOT, "cuda", "CMakeLists.txt"), encoding="utf-8").read()
    head = text[:text.index("\nproject(")]
    assert "set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING" in head     # before project(), so CMake keeps it
    assert "fluidcraft-cuda-archs.txt" in text


def test_coverage():
    cov = _status.coverage
    assert cov("9.0", ["90"]) == "sm_90"
    assert cov("12.0", ["90"]) == "compute_90"                      # PTX of a lower architecture: driver JIT
    assert cov("8.6", ["90"]) is None                               # PTX does not run on an older GPU
    assert cov("8.6", ["86"]) == "sm_86"
    assert cov("8.9", ["86"]) == "sm_86"                            # same major version, lower minor
    assert cov("12.0", ["86", "120"]) == "sm_120"
    assert cov("12.0", ["90-real"]) is None                         # machine code only
    assert cov("12.0", ["90-virtual"]) == "compute_90"
    assert cov("9.0", ["90a"]) == "sm_90"
    assert cov("12.0", ["90a"]) is None                             # architecture-specific code
    assert cov("12.0", ["native"]) is None
    assert cov(None, ["90"]) is None


def test_built_archs(tmp_path):
    mod = tmp_path / "_fluidcraft_kernels.so"
    mod.write_text("")
    exts = {"_fluidcraft_kernels": {"state": "loaded", "path": str(mod)},
            "_fluidcraft_step2d": {"state": "not found"}}
    assert _status.built_archs(exts) is None                        # no file: an older installation
    (tmp_path / _status.ARCH_FILE).write_text("86;120\n")
    assert _status.built_archs(exts) == ["86", "120"]
    assert _status.built_archs({"_fluidcraft_kernels": {"state": "not found"}}) is None


def test_gpu_messages_with_archs():
    a40 = [{"index": 0, "name": "NVIDIA A40", "compute_capability": "8.6"}]
    h200 = [{"index": 0, "name": "NVIDIA H200", "compute_capability": "9.0"}]
    rtx = [{"index": 0, "name": "RTX", "compute_capability": "12.0"}]
    assert _status.gpu_messages(h200, None, "gpu", ["90"]) == []
    msg = _status.gpu_messages(a40, None, "gpu", ["90"])
    assert len(msg) == 1 and "no code for it" in msg[0] and "--arch native" in msg[0]
    msg = _status.gpu_messages(a40, None, "gpu", ["86"])
    assert len(msg) == 2 and "sm_86 code" in msg[0] and "docs/gpus.md" in msg[0]
    msg = _status.gpu_messages(rtx, None, "gpu", ["90"])
    assert len(msg) == 2 and "compute_90 PTX" in msg[0] and "shared memory" in msg[1]


def test_three_d_shared_memory_note():
    assert _status.three_d_fits("9.0") and _status.three_d_fits("10.0")
    assert not _status.three_d_fits("8.6") and not _status.three_d_fits("12.0") and not _status.three_d_fits("8.0")
    assert _status.three_d_fits("7.5")                               # not in the table: no claim
    a40 = [{"index": 0, "name": "NVIDIA A40", "compute_capability": "8.6"}]
    msg = _status.gpu_messages(a40, None, "gpu", ["86"])
    assert len(msg) == 2 and "need up to 190,048" in msg[1] and "generic fine-level" in msg[1] and "101,376 bytes" in msg[1]
    h200 = [{"index": 0, "name": "NVIDIA H200", "compute_capability": "9.0"}]
    assert _status.gpu_messages(h200, None, "gpu", ["90"]) == []


def test_symbolic_archs_and_unknown_capability():
    a40 = [{"index": 0, "name": "NVIDIA A40", "compute_capability": "8.6"}]
    msg = _status.gpu_messages(a40, None, "gpu", ["native"])
    assert "names no architecture" in msg[0] and "no code for it" not in " ".join(msg)
    assert not _status.archs_known(["all-major"]) and _status.archs_known(["86", "90-real"])
    unknown = [{"index": 0, "name": "GPU", "compute_capability": None}]
    msg = _status.gpu_messages(unknown, None, "gpu", ["90"])
    assert msg == ["GPU 0 (GPU): compute capability unknown; the installed CUDA modules were built for 90"]


def _fake_nvidia_smi(tmp_path, body):
    exe = tmp_path / "nvidia-smi"
    exe.write_text("#!/bin/sh\n" + body + "\n")
    exe.chmod(0o755)
    return {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}"}


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="cuda/install.sh is a bash script for Linux")
def test_install_script_native_survives_a_failing_nvidia_smi(tmp_path):
    for body, want in (("exit 9", "-DCMAKE_CUDA_ARCHITECTURES=native "),
                       ("echo 'No devices were found'; exit 0", "-DCMAKE_CUDA_ARCHITECTURES=native "),
                       ("printf '8.6\\n12.0\\n'", "-DCMAKE_CUDA_ARCHITECTURES=120\\;86 ")):
        res = subprocess.run(["bash", os.path.join(ROOT, "cuda", "install.sh"), "--dry-run", "--python", sys.executable,
                              "--arch", "native", "--prefix", "/tmp/fluidcraft-ext-dry",
                              "--build", "/tmp/fluidcraft-build-dry"],
                             capture_output=True, text=True, timeout=120, env=_fake_nvidia_smi(tmp_path, body))
        assert res.returncode == 0, (body, res.stderr)
        assert want in res.stdout, (body, res.stdout)


def test_cmake_replaces_a_default_cmake_cached_itself():
    text = open(os.path.join(ROOT, "cuda", "CMakeLists.txt"), encoding="utf-8").read()
    after = text[text.index("\nproject("):]
    assert 'PROPERTY HELPSTRING)' in after and 'STREQUAL "CUDA architectures")' in after
    assert "CMAKE_CUDA_ARCHITECTURES_NATIVE" in after                   # native written as resolved


def test_backend_switch(monkeypatch):
    from fluidcraft.cuda import step3d
    from fluidcraft.cuda.kernels import _ext
    monkeypatch.setenv("FLUIDCRAFT_BACKEND", "reference")
    step3d.extension.cache_clear()
    _ext.extension.cache_clear()
    try:
        assert step3d.extension() is None and not step3d.available()
        assert "FLUIDCRAFT_BACKEND=reference" in step3d.unavailable_reason()
        assert _ext.extension() is None
    finally:
        monkeypatch.delenv("FLUIDCRAFT_BACKEND")
        step3d.extension.cache_clear()
        _ext.extension.cache_clear()
    from fluidcraft import _backend
    monkeypatch.setenv("FLUIDCRAFT_BACKEND", "gpu")
    with pytest.warns(RuntimeWarning, match="ignored"):
        assert _backend.requested() is None                   # an unknown value counts as unset, with a warning
    assert not _backend.reference_forced()


def test_tier_is_the_harness_detect(monkeypatch):
    import fluidcraft
    from fluidcraft.harness import tier
    monkeypatch.setattr(tier, "detect", lambda: {"tier": "B", "kernels": "fallback"})
    assert fluidcraft.tier() == {"tier": "B", "kernels": "fallback"}


def test_process_env_declares_the_backend_and_fallback_switches():
    from fluidcraft.harness import knobs
    assert {"FLUIDCRAFT_BACKEND", "FLUIDCRAFT_POISSON3D_FALLBACK"} <= set(knobs.PROCESS_ENV)
    assert "FLUIDCRAFT_TIER" not in knobs.PROCESS_ENV           # a reporting override, never a declared knob here


def test_memory_estimate_and_fit(monkeypatch):
    from fluidcraft import capacity
    monkeypatch.setitem(capacity.BYTES_PER_CELL, "step3d", (500.0, 800.0))
    assert capacity.memory_estimate(1e6, "step3d") == 500_000_000
    assert capacity.memory_estimate(1e6, "step3d", float64_cycle=True) == 800_000_000
    monkeypatch.setitem(capacity.FIXED_BYTES, "step3d", 1.0e8)
    assert capacity.memory_estimate(1e6, "step3d") == 600_000_000
    monkeypatch.delitem(capacity.FIXED_BYTES, "step3d")
    with pytest.raises(KeyError):
        capacity.memory_estimate(1e6, "deform3d")              # no figure for the path: no claim
    capacity.require(1e12, "deform3d")
    gib = capacity.GIB
    fit = capacity.memory_fit(1e8, "step3d", free=int(12 * gib), total=int(12 * gib))
    assert fit["fits"] is False and "needs about 46.6 GB" in fit["message"] and "this GPU has 12.0 GB" in fit["message"]
    assert capacity.memory_fit(1e6, "step3d", free=int(12 * gib), total=int(12 * gib))["fits"] is True
    # the rule is the total memory: 10.7 GB fits a 12 GB GPU with 2 GB free (a refusal must never stop a run that fits)
    assert capacity.memory_fit(2.14e7, "step3d", free=int(2 * gib), total=int(12 * gib))["fits"] is True


def test_harness_memory_fit_interface(monkeypatch):
    from fluidcraft import capacity
    monkeypatch.setitem(capacity.BYTES_PER_CELL, "step3d", (500.0, 800.0))
    monkeypatch.setattr(capacity, "device_memory", lambda: (int(8 * capacity.GIB), int(12 * capacity.GIB)))
    r = _status.memory_fit(1e6, "certify")
    assert set(r) >= {"fits", "needs_gb", "have_gb"} and r["fits"] is True and r["stage"] == "certify"
    assert abs(r["needs_gb"] - 5e8 / capacity.GIB) < 1e-12 and abs(r["have_gb"] - 12.0) < 1e-12
    assert abs(r["free_gb"] - 8.0) < 1e-12
    assert _status.memory_fit(1e8, "full")["fits"] is False
    monkeypatch.setattr(capacity, "device_memory", lambda: None)
    r = _status.memory_fit(1e8, "full")
    assert r["fits"] is True and r["have_gb"] is None                   # no device memory known: no claim


def test_detect_reports_the_fast_or_fallback_kernels(monkeypatch):
    from fluidcraft.cuda import poisson3d
    from fluidcraft.harness import tier

    class Ext:
        optin = 101376

        @classmethod
        def device_info(cls):
            return (1, 2, cls.optin)

    monkeypatch.setattr(poisson3d, "extension", lambda: Ext)
    monkeypatch.delenv("FLUIDCRAFT_POISSON3D_FALLBACK", raising=False)
    assert tier._kernels(True) == ("fallback", 101376)       # A40, GeForce RTX: the generic fine level
    Ext.optin = 232448
    assert tier._kernels(True) == ("fast", 232448)           # H200
    Ext.optin = 166912
    assert tier._kernels(True) == ("fallback", 166912)       # A100: the float64 cycle falls back
    Ext.optin = 232448
    monkeypatch.setenv("FLUIDCRAFT_POISSON3D_FALLBACK", "1")
    assert tier._kernels(True) == ("fallback", 232448)       # forced on an H200
    assert tier._kernels(False) == (None, None)


def test_require_refuses_only_what_cannot_fit(monkeypatch):
    from fluidcraft import capacity
    monkeypatch.setitem(capacity.BYTES_PER_CELL, "step3d", (500.0, 800.0))
    gib = capacity.GIB
    monkeypatch.setattr(capacity, "device_memory", lambda: (int(10 * gib), int(12 * gib)))
    capacity.require(2.0e7, "step3d")                       # 9.3 GB of a 12 GB GPU
    capacity.require(2.3e7, "step3d")                       # 10.7 GB: above the free 10 GB, below 0.9 x 12 GB
    with pytest.raises(capacity.DoesNotFit, match="needs about 23.3 GB.*this GPU has 12.0 GB"):
        capacity.require(5.0e7, "step3d")
    monkeypatch.setattr(capacity, "device_memory", lambda: None)
    capacity.require(5.0e9, "step3d")                       # memory not known: no claim


def test_cases_refuse_up_front_with_a_record(monkeypatch, tmp_path):
    from fluidcraft import capacity
    from fluidcraft.cases.heat import coldplate_hotspot_3d
    gib = capacity.GIB
    monkeypatch.setitem(capacity.CASE_MEMORY, "coldplate-hotspot-3d", (1.0e9, 3000.0))
    monkeypatch.setattr(capacity, "device_memory", lambda: (int(10 * gib), int(12 * gib)))
    _, cells, ghost = coldplate_hotspot_3d.layout(32)
    shape = [c + 2 * g for c, g in zip(cells, ghost)]
    with pytest.raises(capacity.DoesNotFit) as e:
        capacity.require_case("coldplate-hotspot-3d", shape, "coldplate")
    r = e.value.result()
    assert r["reason"] == "memory" and r["needs_gb"] > r["have_gb"] == r["total_gb"] == 12.0 and r["free_gb"] == 10.0
    assert str(e.value).startswith("does not fit this GPU: needs about") and r["message"] == str(e.value)
    assert isinstance(e.value, RuntimeError)
    capacity.require_case("coldplate-hotspot-3d", (64, 64, 64))                  # fits
    # the case records the refusal and never sets up the grid
    monkeypatch.setattr(coldplate_hotspot_3d, "run", lambda *a, **k: pytest.fail("set up a grid that cannot fit"))
    monkeypatch.setenv("FLUIDCRAFT_COLDPLATE_GRIDS", "32")
    monkeypatch.setenv("FLUIDCRAFT_COLDPLATE_DIR", str(tmp_path))
    out = coldplate_hotspot_3d.run_h5(quick=True)
    assert out["passed"] is False and out["refused"]["grids"] == [32] and out["refused"]["reason"] == "memory"
    assert out["runs"] == [{"nc": 32, "refused": {k: v for k, v in out["refused"].items() if k != "grids"}}]
    monkeypatch.setitem(capacity.CASE_MEMORY, "coldplate-hotspot-3d", None)
    capacity.require_case("coldplate-hotspot-3d", shape)                         # no figure: no claim
    monkeypatch.setitem(capacity.CASE_MEMORY, "coldplate-hotspot-3d", (1.0e9, 3000.0))
    monkeypatch.setattr(capacity, "device_memory", lambda: None)
    capacity.require_case("coldplate-hotspot-3d", shape)                         # memory not known: no claim


@pytest.mark.parametrize("case", ["coldplate-hotspot-3d", "chip-micropillars-3d"])
def test_case_needs_gb_is_the_refusals_figure(monkeypatch, tmp_path, case):
    from fluidcraft import capacity
    from fluidcraft.cases.heat import coldplate_hotspot_3d, chip_micropillars_3d
    key = case
    monkeypatch.setitem(capacity.CASE_MEMORY, key, (5.0e8, 2500.0))
    monkeypatch.setattr(capacity, "device_memory", lambda: (int(4 * capacity.GIB), int(12 * capacity.GIB)))
    for m in (coldplate_hotspot_3d, chip_micropillars_3d):
        monkeypatch.setattr(m, "run", lambda *a, **k: {"resume": True})    # a grid that fits (h5's 8 and 16)
    monkeypatch.setenv("FLUIDCRAFT_COLDPLATE_DIR", str(tmp_path))
    monkeypatch.setenv("FLUIDCRAFT_MICROPILLARS_DIR", str(tmp_path))
    for var in ("FLUIDCRAFT_COLDPLATE_GRIDS", "FLUIDCRAFT_MICROPILLARS_GRIDS", "FLUIDCRAFT_MICROPILLARS_ROWS"):
        monkeypatch.delenv(var, raising=False)
    out = (coldplate_hotspot_3d.run_h5 if key == "coldplate-hotspot-3d" else chip_micropillars_3d.run_h11)(quick=True)
    needs = capacity.case_needs_gb(case, quick=True)
    assert out["refused"]["needs_gb"] == needs > 4.0
    monkeypatch.setitem(capacity.CASE_MEMORY, key, None)
    assert capacity.case_needs_gb(case) is None


def test_recorded_h200_runs_are_never_refused(monkeypatch):
    """The H200 (143,771 MiB in all) with the figures on record: the recorded chip-micropillars-3d run (12 rows at
    3.125 um, 2048 x 128 x 256 = 6.7e7 cells, the report's heat showcase), coldplate-hotspot-3d's largest grid, 512^3 on
    the 3D core, bounded and on the periodic box. None may be refused, free memory or not."""
    from fluidcraft import capacity
    total = 143771 * 2 ** 20
    monkeypatch.setattr(capacity, "device_memory", lambda: (int(0.5 * total), total))
    capacity.require_case("chip-micropillars-3d", (2048, 128, 256))
    capacity.require_case("coldplate-hotspot-3d", capacity.case_shape("coldplate-hotspot-3d", quick=False))
    for path in ("step3d", "step3d_periodic", "rigid3d", "swim3d"):
        for f64 in (False, True):
            capacity.require(512.0 ** 3, path, f64)
    # the laptop (12,227 MiB): both quick cases refused before their set-up
    monkeypatch.setattr(capacity, "device_memory", lambda: (11 * 2 ** 30, 12227 * 2 ** 20))
    for case in ("chip-micropillars-3d", "coldplate-hotspot-3d"):
        with pytest.raises(capacity.DoesNotFit):
            capacity.require_case(case, capacity.case_shape(case, quick=True))
    # inside a case that require_case cleared, the per-object checks are skipped
    with capacity.cleared("chip-micropillars-3d"):
        capacity.require(1e12, "heat3d")
    with pytest.raises(capacity.DoesNotFit):
        capacity.require(1e12, "heat3d")
