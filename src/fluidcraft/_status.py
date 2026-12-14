"""What this installation can run: :func:`fluidcraft.status`.

The report covers the JAX side (version, backend, devices, float64), the GPUs (name, compute capability, memory) and
the five CUDA extension modules of ``cuda/`` (loaded, not found, or found but failed to load, with the loader's own
error text), and ends with what to do about each gap. It only reports: the package's own loaders
(``fluidcraft.cuda.kernels._ext`` and the ``extension()`` functions in ``fluidcraft.cuda``) are unchanged and still treat a
module that does not import as absent, so that the tests that need it skip.

    >>> import fluidcraft
    >>> fluidcraft.status()           # prints the report and returns it as a dict
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys

from . import _backend

# The extension modules, the CMake option that builds each one (cuda/CMakeLists.txt), the options it also needs, the
# folder of the build tree it lands in, and the Python modules that load it. Only these names count: a module of an
# earlier build under another name is never reported as loaded, and "requires" names a class the module of this
# build exports, so that a stale module under the same name is reported as failed (rebuild into a new build folder).
EXTENSIONS = {
    "_fluidcraft_kernels": {"option": None, "needs": (), "build_dir": "kernels",
                            "used_by": ("fluidcraft.cuda.kernels",)},
    "_fluidcraft_step2d": {"option": "FLUIDCRAFT_WITH_STEP2D", "needs": ("FLUIDCRAFT_WITH_BODY2D",),
                           "build_dir": "step2d", "used_by": ("fluidcraft.cuda.step2d",), "requires": ("Flow",)},
    "_fluidcraft_body2d": {"option": "FLUIDCRAFT_WITH_BODY2D", "needs": (), "build_dir": "body2d",
                           "used_by": ("fluidcraft.cuda.body2d",)},
    "_fluidcraft_poisson3d": {"option": "FLUIDCRAFT_WITH_POISSON3D", "needs": (), "build_dir": "poisson3d",
                              "used_by": ("fluidcraft.cuda.poisson3d", "fluidcraft.cuda.helmholtz3d")},
    "_fluidcraft_step3d": {"option": "FLUIDCRAFT_WITH_STEP3D", "needs": ("FLUIDCRAFT_WITH_POISSON3D",),
                           "build_dir": "step3d",
                           "used_by": ("fluidcraft.cuda.step3d", "fluidcraft.cuda.heat3d", "fluidcraft.cuda.deform3d",
                                       "fluidcraft.cuda.rigid3d", "fluidcraft.cuda.swim3d", "fluidcraft.cuda.ib3d")},
}
OFF_BY_DEFAULT = ()
TARGET_CC = "9.0"
TESTED_JAX = "0.12.0.1"
SM90_NOTE = "the CUDA layer is built for sm_90 and tested on H200; the JAX reference layer runs anywhere JAX runs"
# Written by `cmake --install` beside the modules (cuda/CMakeLists.txt): the CMAKE_CUDA_ARCHITECTURES of the build.
ARCH_FILE = "fluidcraft-cuda-archs.txt"
OTHER_GPUS = "docs/gpus.md lists what was measured on GPUs other than the H200"
# Dynamic shared memory one thread block may opt in to, by compute capability (bytes; CUDA programming guide), and the
# most that the streaming fine-level kernels of the 3D pressure solver (cuda/poisson3d, under every 3D module) need with
# their static shared memory: 190,048 bytes for the float64 V-cycle (163,104 for float32). Below it the solver runs
# its generic fine-level kernels (cuda/poisson3d/src/fine_fallback.cuh): the same results, slower.
SMEM_OPTIN = {"8.0": 166912, "8.6": 101376, "8.7": 166912, "8.9": 101376, "9.0": 232448, "10.0": 232448,
              "12.0": 101376, "12.1": 101376}
POISSON3D_SMEM = 190048
THREE_D = "poisson3d, step3d"
# CMake's words for a list it resolves itself: an arch file that holds one of them names no architecture.
SYMBOLIC_ARCHS = ("native", "all", "all-major")


def archs_known(archs: list) -> bool:
    """Whether an architecture list names architectures (no ``native``, ``all`` or ``all-major``)."""
    return not any(a in SYMBOLIC_ARCHS for a in archs)


def build_hint(name: str) -> str:
    """How the module ``name`` is built: the CMake option (and what it needs), or that every build makes it."""
    spec = EXTENSIONS[name]
    if spec["option"] is None:
        how = "built by every configuration of cuda/"
    else:
        default = "off by default" if spec["option"] in OFF_BY_DEFAULT else "on by default"
        how = f"CMake option -D{spec['option']}=ON ({default})"
        if spec["needs"]:
            how += ", which also needs " + " and ".join(f"{n}=ON" for n in spec["needs"])
    return how + "; build and install with cuda/install.sh (docs/install.md)"


def extension_state(name: str, importer=importlib.import_module) -> dict:
    """``{"state": "loaded" | "not found" | "failed", ...}`` for one extension module.

    "not found" is a module that is not on ``sys.path``; "failed" is one that is there but raised while loading (the
    error text is kept: a module built for another Python, a missing driver library, ...).
    """
    spec = EXTENSIONS[name]
    out = {"name": name, "used_by": list(spec["used_by"]), "cmake_option": spec["option"],
           "build_dir": spec["build_dir"]}
    try:
        mod = importer(name)
    except ModuleNotFoundError as ex:
        if ex.name not in (None, name):
            out.update(state="failed", error=f"{type(ex).__name__}: {ex}")
        else:
            out.update(state="not found", hint=build_hint(name))
        return out
    except (ImportError, OSError) as ex:
        out.update(state="failed", error=f"{type(ex).__name__}: {ex}")
        return out
    lacking = [c for c in spec.get("requires", ()) if not hasattr(mod, c)]
    if lacking:
        out.update(state="failed", path=getattr(mod, "__file__", None),
                   error=f"a module of an earlier build: it has no {', '.join(lacking)}; rebuild into a new, empty "
                         f"build folder ({build_hint(name)})")
        return out
    out.update(state="loaded", path=getattr(mod, "__file__", None))
    return out


def _cc_text(cc) -> str | None:
    if cc is None:
        return None
    text = str(cc).strip()
    if not text:
        return None
    if "." not in text and text.isdigit() and len(text) >= 2:          # "90" -> "9.0"
        text = text[:-1] + "." + text[-1]
    return text


def built_archs(exts: dict) -> list | None:
    """The GPU architectures of the installed modules (``["90"]``, ``["86", "120"]``, ...), read from
    :data:`ARCH_FILE` in the folder of the first loaded module; ``None`` when no module is loaded or the file is
    absent (a build tree, or an installation from before the file existed)."""
    for e in exts.values():
        if e.get("state") != "loaded" or not e.get("path"):
            continue
        try:
            with open(os.path.join(os.path.dirname(e["path"]), ARCH_FILE), encoding="utf-8") as f:
                text = f.read()
        except OSError:
            return None
        archs = [a for a in text.replace(",", ";").replace(" ", ";").strip().split(";") if a]
        return archs or None
    return None


def coverage(cc: str | None, archs: list) -> str | None:
    """How a build of the architectures ``archs`` (CMake's notation: ``86``, ``90-real``, ``90-virtual``, ``90a``)
    runs on a GPU of compute capability ``cc`` ("8.6"): ``"sm_86"`` (machine code that runs there: same major
    version, minor version not above the GPU's), ``"compute_90"`` (only PTX of a lower or equal architecture, compiled
    by the driver at first use), or ``None`` (no code for it, or an entry that is not a number such as ``native``)."""
    if not cc or "." not in cc:
        return None
    try:
        major, minor = (int(v) for v in cc.split(".", 1))
    except ValueError:
        return None
    sass, ptx = [], []
    for a in archs:
        kind = "both"
        if a.endswith("-real"):
            a, kind = a[:-5], "real"
        elif a.endswith("-virtual"):
            a, kind = a[:-8], "virtual"
        exact = a.endswith(("a", "f"))         # 90a, 100f: architecture-specific code, this GPU only
        num = a.rstrip("af")
        if not num.isdigit() or len(num) < 2:
            continue
        am, an = int(num[:-1]), int(num[-1])
        if kind != "virtual" and am == major and (an == minor if exact else an <= minor):
            sass.append((am, an))
        if kind != "real" and not exact and (am, an) <= (major, minor):
            ptx.append((am, an))
    if sass:
        am, an = max(sass)
        return f"sm_{am}{an}"
    if ptx:
        am, an = max(ptx)
        return f"compute_{am}{an}"
    return None


def three_d_fits(cc: str | None) -> bool:
    """Whether the 3D pressure solver's streaming fine-level kernels fit the shared memory per block of a GPU of
    compute capability ``cc`` (``True`` when the capability is not in :data:`SMEM_OPTIN`); otherwise it runs its
    generic fine-level kernels."""
    return cc not in SMEM_OPTIN or SMEM_OPTIN[cc] >= POISSON3D_SMEM


def nvidia_smi_gpus(runner=subprocess.run) -> list | None:
    """The GPUs that ``nvidia-smi`` lists (index, name, compute capability, memory in MiB), or ``None`` without it.

    Restricted to ``CUDA_VISIBLE_DEVICES`` when that is a list of indices."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        res = runner([exe, "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    gpus = []
    for line in res.stdout.strip().splitlines():
        part = [p.strip() for p in line.split(",")]
        if len(part) < 5:
            continue
        try:
            mem = int(float(part[3]))
        except ValueError:
            mem = None
        gpus.append({"index": int(part[0]) if part[0].isdigit() else part[0], "name": part[1],
                     "compute_capability": _cc_text(part[2]), "memory_mib": mem, "driver": part[4],
                     "source": "nvidia-smi"})
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and all(v.strip().isdigit() for v in visible.split(",") if v.strip()):
        keep = {int(v) for v in visible.split(",") if v.strip()}
        gpus = [g for g in gpus if g["index"] in keep]
    return gpus


def jax_gpus(jax) -> list:
    """The GPUs that JAX sees (an empty list without a GPU backend)."""
    try:
        devs = jax.devices("gpu")
    except RuntimeError:
        return []
    out = []
    for d in devs:
        mem = None
        try:
            stats = d.memory_stats() or {}
            if stats.get("bytes_limit"):
                mem = int(stats["bytes_limit"] // 2**20)
        except Exception:  # noqa: BLE001 - memory statistics are optional
            mem = None
        out.append({"index": d.id, "name": getattr(d, "device_kind", str(d)),
                    "compute_capability": _cc_text(getattr(d, "compute_capability", None)),
                    "jax_bytes_limit_mib": mem, "source": "jax"})
    return out


def gpu_messages(jax_list: list, smi_list: list | None, backend: str, archs: list | None = None) -> list:
    """What the GPUs found mean for the two layers (the reference layer and the CUDA layer). ``archs``: the
    architectures of the installed modules (:func:`built_archs`), when known."""
    msgs = []
    seen = jax_list or (smi_list or [])
    if not seen:
        msgs.append(f"no CUDA GPU found (JAX backend: {backend}): the CUDA layer needs an NVIDIA GPU (built for "
                    f"sm_90 by default; {OTHER_GPUS}); the JAX reference layer (fluidcraft.ref) runs here")
        return msgs
    if not jax_list and smi_list:
        msgs.append(f"nvidia-smi lists {len(smi_list)} GPU(s) but JAX has no GPU backend (backend: {backend}): "
                    "install jax[cuda12] on Linux to use them; the JAX reference layer runs here on the CPU")
    for g in seen:
        cc = g.get("compute_capability")
        if archs is not None:
            built = ", ".join(archs)
            if cc is None:
                msgs.append(f"GPU {g['index']} ({g['name']}): compute capability unknown; the installed CUDA modules "
                            f"were built for {built}")
                continue
            if not archs_known(archs):
                msgs.append(f"GPU {g['index']} ({g['name']}), compute capability {cc}: the installed CUDA modules were "
                            f"built for {built}, which names no architecture, so this report cannot tell whether "
                            f"they carry code for it; cuda/install.sh --arch native records the list")
                cov = "unknown"
            else:
                cov = coverage(cc, archs)
            if cov is None:
                msgs.append(f"GPU {g['index']} ({g['name']}), compute capability {cc}: the installed CUDA modules "
                            f"carry no code for it (built for {built}); rebuild them with cuda/install.sh --arch native")
            elif cov == "unknown":
                pass
            elif cov.startswith("compute_"):
                msgs.append(f"GPU {g['index']} ({g['name']}), compute capability {cc}: the installed CUDA modules "
                            f"(built for {built}) run there as {cov} PTX that the driver compiles at first use; "
                            f"cuda/install.sh --arch native builds machine code for it; {OTHER_GPUS}")
            elif cc != TARGET_CC:
                msgs.append(f"GPU {g['index']} ({g['name']}), compute capability {cc}: the installed CUDA modules "
                            f"carry {cov} code for it (built for {built}); {OTHER_GPUS}")
            if cov is not None and not three_d_fits(cc):
                msgs.append(f"GPU {g['index']} ({g['name']}) lets a thread block use {SMEM_OPTIN[cc]:,} bytes of "
                            f"shared memory; the streaming fine-level kernels of the 3D pressure solver need up to "
                            f"{POISSON3D_SMEM:,}, so the 3D parts of the CUDA layer ({THREE_D}) run its generic fine-level "
                            f"kernels here: the same results, slower ({OTHER_GPUS})")
        elif cc is None:
            msgs.append(f"GPU {g['index']} ({g['name']}): compute capability unknown; {SM90_NOTE}")
        elif cc != TARGET_CC:
            msgs.append(f"GPU {g['index']} ({g['name']}) has compute capability {cc}, not {TARGET_CC}: {SM90_NOTE}; "
                        f"for this GPU build with cuda/install.sh --arch native ({OTHER_GPUS})")
    return msgs


def collect() -> dict:
    """The report as a dict (no printing)."""
    import jax
    import jaxlib

    from . import __version__

    backend = jax.default_backend()
    jl = jax_gpus(jax)
    smi = nvidia_smi_gpus()
    exts = {name: extension_state(name) for name in EXTENSIONS}
    msgs = []
    if jax.__version__ != TESTED_JAX:
        msgs.append(f"JAX {jax.__version__}: the tested version is {TESTED_JAX}")
    if not jax.config.jax_enable_x64:
        msgs.append("float64 is off in this process: the reference layer is verified in float64, and the bench "
                    "entry points and the tests turn it on; in a script of your own call "
                    "jax.config.update('jax_enable_x64', True) before creating arrays")
    archs = built_archs(exts)
    msgs += gpu_messages(jl, smi, backend, archs)
    missing = [n for n, e in exts.items() if e["state"] == "not found"]
    failed = [n for n, e in exts.items() if e["state"] == "failed"]
    if len(missing) == len(EXTENSIONS):
        msgs.append("no CUDA extension module found on sys.path: build and install them with cuda/install.sh "
                    "(docs/install.md); the JAX reference layer does not need them")
    else:
        for n in missing:
            msgs.append(f"{n} not found on sys.path: {exts[n]['hint']}")
    for n in failed:
        msgs.append(f"{n} is on sys.path but failed to load: {exts[n]['error']}")
    if archs is None:
        cc_ok = bool(jl) and all(g.get("compute_capability") == TARGET_CC for g in jl)
    elif not archs_known(archs):
        cc_ok = bool(jl)               # not known: no claim either way (the notes say so)
    else:
        cc_ok = bool(jl) and all(coverage(g.get("compute_capability"), archs) is not None for g in jl)
    if jl and os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").lower() != "false":
        msgs.append("XLA_PYTHON_CLIENT_PREALLOCATE is not 'false': JAX takes most of the GPU memory at start and the "
                    "CUDA layer allocates its own memory beside it; set XLA_PYTHON_CLIENT_PREALLOCATE=false before "
                    "Python starts")
    loaded = [n for n, e in exts.items() if e["state"] == "loaded"]
    try:
        wanted = _backend.requested()
    except ValueError as ex:
        wanted = None
        msgs.append(str(ex))
    try:
        from .harness.tier import detect

        tier = detect()
    except Exception as ex:  # noqa: BLE001 - reported, not raised
        tier = {"tier": None, "why": f"{type(ex).__name__}: {ex}"}
    if wanted == "cuda" and not tier.get("device_layer"):
        msgs.append(f"{_backend.ENV}=cuda, but the CUDA layer cannot run here: {tier.get('why')}")
    try:
        importlib.import_module("fluidcraft.ref")
        ref = {"ok": True}
    except Exception as ex:  # noqa: BLE001 - reported, not raised
        ref = {"ok": False, "error": f"{type(ex).__name__}: {ex}"}
        msgs.append(f"fluidcraft.ref failed to import: {ref['error']}")
    return {
        "fluidcraft": __version__,
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "jax": {"version": jax.__version__, "jaxlib": jaxlib.__version__, "backend": backend,
                "devices": [str(d) for d in jax.devices()], "x64": bool(jax.config.jax_enable_x64)},
        "env": {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR",
                                               "CUDA_VISIBLE_DEVICES")},
        "gpus": {"jax": jl, "nvidia_smi": smi},
        "extensions": exts,
        "reference_layer": ref,
        "tier": tier,
        "cuda_layer": {"gpu_ready": cc_ok, "archs": archs, "three_d": bool(jl) and all(
                           three_d_fits(g.get("compute_capability")) for g in jl), "loaded": loaded, "not_found": missing, "failed": failed,
                       "ready": cc_ok and len(loaded) == len(EXTENSIONS)},
        "messages": msgs,
    }


def format_report(st: dict) -> str:
    """The report as text."""
    j = st["jax"]
    lines = [f"fluidcraft {st['fluidcraft']}  (Python {st['python']}, {st['platform']})",
             f"JAX {j['version']} (jaxlib {j['jaxlib']}), backend {j['backend']}, float64 "
             f"{'on' if j['x64'] else 'off'}",
             "  devices: " + ", ".join(j["devices"])]
    env = ", ".join(f"{k}={v}" for k, v in st["env"].items() if v is not None)
    lines.append("  environment: " + (env or "(no XLA or CUDA variables set)"))
    lines.append("GPUs")
    jl, smi = st["gpus"]["jax"], st["gpus"]["nvidia_smi"]
    for g in jl:
        mem = "" if g.get("jax_bytes_limit_mib") is None else f", JAX memory limit {g['jax_bytes_limit_mib']} MiB"
        lines.append(f"  JAX gpu {g['index']}: {g['name']}, compute capability {g['compute_capability']}{mem}")
    for g in smi or []:
        lines.append(f"  nvidia-smi {g['index']}: {g['name']}, compute capability {g['compute_capability']}, "
                     f"{g['memory_mib']} MiB, driver {g['driver']}")
    if not jl and not smi:
        lines.append("  none")
    lines.append("CUDA extension modules")
    width = max(len(n) for n in st["extensions"])
    for n, e in st["extensions"].items():
        detail = e.get("path") or e.get("error") or ""
        lines.append(f"  {n:<{width}}  {e['state']:<9}  {detail}".rstrip())
    c = st["cuda_layer"]
    ref = "imports" if st["reference_layer"]["ok"] else "failed to import"
    if c.get("archs") is None:
        gpu = "sm_90" if c["gpu_ready"] else "not sm_90 or none"
    else:
        covs = [coverage(g.get("compute_capability"), c["archs"]) for g in jl]
        if not jl:
            gpu = "none"
        elif not archs_known(c["archs"]):
            gpu = "coverage not recorded (built for " + ", ".join(c["archs"]) + ")"
            if not c.get("three_d", True):
                gpu += "; 3D on the generic fine level"
        elif c["gpu_ready"]:
            gpu = ", ".join(cv if cv.startswith("sm_") else f"{cv} PTX" for cv in covs)
            if not c.get("three_d", True):
                gpu += "; 3D on the generic fine level"
        else:
            gpu = "not covered by the build (" + ", ".join(c["archs"]) + ")"
    t = st.get("tier") or {}
    if t.get("tier"):
        kern = {"fast": "the fast 3D kernels", "fallback": "the fallback 3D kernels (generic fine level)"}
        lines.append(f"Tier {t['tier']}: {t.get('device')}, CUDA layer {'runs' if t.get('device_layer') else 'not used'}"
                     + (f", {kern[t['kernels']]}" if t.get("kernels") in kern else "")
                     + (f" ({t['why']})" if t.get("why") else ""))
    lines.append(f"Reference layer (fluidcraft.ref): {ref}.  CUDA layer: "
                 f"{'ready' if c['ready'] else 'not ready'} ({len(c['loaded'])} of {len(st['extensions'])} "
                 f"modules loaded, GPU {gpu})")
    if st["messages"]:
        lines.append("Notes")
        lines += [f"  - {m}" for m in st["messages"]]
    return "\n".join(lines)


def status(show: bool = True) -> dict:
    """What this installation can run. Prints the report (``show``) and returns it as a dict.

    Keys: ``jax`` (version, backend, devices, x64), ``gpus`` (as JAX and ``nvidia-smi`` see them), ``extensions``
    (per module: ``state`` "loaded", "not found" or "failed", with the path, the build hint or the loader's error),
    ``cuda_layer`` (``ready`` when every module loads and the build covers every GPU JAX sees: sm_90 when the
    installation does not record its architectures) and ``messages`` (each gap
    with what to do about it).
    """
    st = collect()
    if show:
        print(format_report(st))
    return st


def memory_fit(cells: float, stage: str = "full", path: str = "step3d") -> dict:
    """``{"fits": bool, "needs_gb": float, "have_gb": float | None, "message": str, "stage": str, "path": str}`` for
    a 3D run whose finest grid has ``cells`` cells (the harness's interface; ``stage`` is a label such as "certify",
    "full" or "lockstep" and is returned as given). The estimate and the rule are those of
    :func:`fluidcraft.capacity.memory_fit` (``fits`` False only when the estimate is above 0.9 of the GPU's total
    memory); ``have_gb`` is that total, ``free_gb`` the free memory. Without a known device memory ``fits`` is True
    and ``have_gb`` None (no claim), and so is it for a path without a measured figure."""
    from . import capacity

    try:
        fit = capacity.memory_fit(cells, path)
    except KeyError:
        return {"fits": True, "needs_gb": None, "have_gb": None, "stage": stage, "path": path,
                "message": f"no measured bytes per cell for {path}"}
    have, free = fit["total_bytes"], fit["free_bytes"]
    return {"fits": fit["fits"] is not False, "needs_gb": fit["need_bytes"] / capacity.GIB,
            "have_gb": None if have is None else have / capacity.GIB,
            "free_gb": None if free is None else free / capacity.GIB, "message": fit["message"], "stage": stage,
            "path": path}
