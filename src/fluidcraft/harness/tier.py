"""The hardware tier of this machine, picked automatically, and what the gates do on each.

* **A**: an NVIDIA server GPU of compute capability 9.0 (H200 class): the fast path of the CUDA layer.
* **B**: another NVIDIA GPU: the CUDA layer's portable build, measured on the GPUs the installation guide lists.
* **C**: no NVIDIA GPU on the machine: the JAX reference layer only, on the CPU.

The tier comes from the machine, not from JAX's device list or the environment: an NVIDIA GPU is present when
``nvidia-smi`` lists one (every GPU of the machine, whatever ``CUDA_VISIBLE_DEVICES`` says), when the driver's
device nodes exist, or when JAX sees one. Its compute capability is read from ``nvidia-smi`` first, so a process
with ``JAX_PLATFORMS=cpu`` on an H200 is still tier A.

On tiers A and B every gate runs as before and the device lockstep is required: a GPU machine whose CUDA layer is
missing or broken gets ordinary ``n/a`` rows (an ``incomplete`` verdict), never a pass. Only on tier C, decided by
the judge process itself (:func:`reference_only_here`), are the stages that need the CUDA layer ``n/a`` with the
reason :data:`NO_DEVICE` and deferred, and a gate whose every other required check passes gives
:data:`REFERENCE_PASS`, which names the device lockstep that did not run and where it runs (:data:`DEFERRED`).
``FLUIDCRAFT_TIER=C`` shows what a machine without a GPU would see; it is recorded (``forced``) and never makes a
GPU machine's gate pass.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess

NO_DEVICE = "no CUDA device layer on this machine"
REFERENCE_PASS = "pass (reference layer)"
DEFERRED = ("the device lockstep was not run here; it runs on a machine with an NVIDIA GPU and the CUDA layer "
            "(tier A or B) or in the project's CI before the change merges")
TARGET_CC = "9.0"


@functools.lru_cache(maxsize=1)
def nvidia_gpus() -> tuple:
    """``((name, compute capability), ...)`` of every NVIDIA GPU of the machine (``nvidia-smi``, not filtered by
    ``CUDA_VISIBLE_DEVICES``); () when ``nvidia-smi`` is absent or lists none."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return ()
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    try:
        res = subprocess.run([exe, "--query-gpu=name,compute_cap", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20, env=env)
    except (OSError, subprocess.SubprocessError):
        return ()
    if res.returncode != 0:
        return ()
    out = []
    for line in res.stdout.strip().splitlines():
        part = [p.strip() for p in line.split(",")]
        if part and part[0]:
            out.append((part[0], part[1] if len(part) > 1 else None))
    return tuple(out)


def _jax_gpu():
    try:
        import jax

        backend = jax.default_backend()
    except Exception as ex:  # noqa: BLE001 - reported only
        return f"unavailable: {type(ex).__name__}", None, None
    try:
        gpus = jax.devices("gpu")
    except Exception:  # noqa: BLE001 - no GPU backend in this process (for example JAX_PLATFORMS=cpu)
        gpus = []
    if gpus:
        cc = getattr(gpus[0], "compute_capability", None)
        return backend, getattr(gpus[0], "device_kind", str(gpus[0])), None if cc is None else str(cc)
    return backend, None, None


def _device_layer() -> tuple[bool, str]:
    try:
        from ..cuda import step3d
    except Exception as ex:  # noqa: BLE001 - an extension that fails to import is no working device layer
        return False, f"fluidcraft.cuda.step3d: {type(ex).__name__}: {ex}"
    try:
        if step3d.available():
            return True, ""
        return False, step3d.unavailable_reason()
    except Exception as ex:  # noqa: BLE001
        return False, f"{type(ex).__name__}: {ex}"


def _driver_nodes() -> bool:
    return any(os.path.exists(p) for p in ("/dev/nvidiactl", "/dev/nvidia0"))


def machine_has_gpu() -> bool:
    """An NVIDIA GPU on this machine (``nvidia-smi``, the driver's device nodes, or JAX), whatever the
    environment of the process says."""
    return bool(nvidia_gpus()) or _driver_nodes() or _jax_gpu()[1] is not None


def _kernels(layer: bool) -> tuple[str | None, int | None]:
    """(``"fast"`` or ``"fallback"``, the GPU's dynamic shared memory per block) of the 3D pressure solver's fine
    level in this process: ``"fallback"`` when a solver of either V-cycle precision takes the generic fine-level
    kernels (a GPU with less shared memory per block than the streaming kernels need, or FLUIDCRAFT_POISSON3D_FALLBACK=1);
    (None, None) without the CUDA layer."""
    if not layer:
        return None, None
    try:
        import numpy as np

        from ..cuda import poisson3d

        optin = int(poisson3d.extension().device_info()[2])
        generic = any(poisson3d.fine_level(t) == "generic" for t in (np.float32, np.float64))
        return ("fallback" if generic else "fast"), optin
    except Exception:  # noqa: BLE001 - no answer is not an error of the run
        return None, None


def detect() -> dict:
    """``{tier, device, compute_capability, backend, device_layer, kernels, smem_optin, why, forced}`` of this machine
    and process. ``kernels``: ``"fast"`` (the streaming fine level of the 3D pressure solver) or ``"fallback"`` (its
    generic fine level: tier B GPUs with less shared memory per block, or FLUIDCRAFT_POISSON3D_FALLBACK=1)."""
    backend, jax_dev, jax_cc = _jax_gpu()
    smi = nvidia_gpus()
    has_gpu = bool(smi) or _driver_nodes() or jax_dev is not None
    device = smi[0][0] if smi else jax_dev
    cc = (smi[0][1] if smi else None) or jax_cc
    layer, why = _device_layer() if has_gpu else (False, "no NVIDIA GPU on this machine")
    if not has_gpu:
        tier = "C"
        device = device or "cpu"
    elif str(cc) == TARGET_CC:
        tier = "A"
    else:
        tier = "B"
    forced = os.environ.get("FLUIDCRAFT_TIER", "").upper() == "C"
    if forced:
        tier, layer, why = "C", False, f"FLUIDCRAFT_TIER=C (machine tier {tier})"
    kernels, optin = _kernels(layer)
    return {"tier": tier, "device": device, "compute_capability": None if cc is None else str(cc),
            "backend": backend, "device_layer": layer, "kernels": kernels, "smem_optin": optin, "why": why or None,
            "forced": forced, "machine_gpu": has_gpu}


def has_device_layer() -> bool:
    return detect()["device_layer"]


def reference_only_here() -> bool:
    """True only on a machine with no NVIDIA GPU (tier C by the machine itself, not by the environment): the only
    case where the device stages are deferred and a gate may say :data:`REFERENCE_PASS`. Judges call this in
    their own process; a flag in a candidate's evidence or report counts only when it says True too."""
    return not machine_has_gpu()


def device_only_na(row: dict) -> dict:
    """Mark an ``n/a`` row as one only the CUDA layer can fill, keeping its own reason. On a machine with an NVIDIA
    GPU the row stays an ordinary ``n/a`` (the device stage is required there)."""
    row = dict(row)
    if not reference_only_here():
        return row
    row["device_only"] = True
    own = row.get("note")
    row["note"] = NO_DEVICE + "; " + DEFERRED + (f" (here: {own})" if own and own != NO_DEVICE else "")
    return row


def is_device_only(row: dict) -> bool:
    return row.get("verdict") == "n/a" and bool(row.get("device_only"))


def honoured(rows: list) -> list:
    """The rows as a judge counts them: ``device_only`` stays only on a machine without an NVIDIA GPU."""
    if reference_only_here():
        return rows
    return [{k: v for k, v in r.items() if k != "device_only"} if r.get("device_only") else r for r in rows]


def is_pass(verdict: str | None) -> bool:
    """A pass, including a pass of the reference layer and a pass with regression cases deferred."""
    return isinstance(verdict, str) and (verdict == "pass" or verdict.startswith("pass ("))


def gpu_memory_gb() -> float | None:
    """The memory of the largest NVIDIA GPU of this machine in GB (``nvidia-smi``, every GPU, whatever
    ``CUDA_VISIBLE_DEVICES`` says), or None without one. The judge's own measure for a memory refusal."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    try:
        res = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    vals = []
    for line in res.stdout.splitlines():
        try:
            vals.append(float(line.strip()) / 1024.0)
        except ValueError:
            pass
    return max(vals) if vals and res.returncode == 0 else None


def case_needs_gb(case: str) -> float | None:
    """The judge's own estimate of the GPU memory a catalogue case's quick run needs (GB, 2^30 bytes), from the
    build's capacity model (``fluidcraft.capacity.case_needs_gb(case, quick=True)``); None when this build has
    none. A memory refusal is honoured only when this estimate, made here, exceeds this machine's GPU memory."""
    try:
        from .. import capacity
    except Exception:  # noqa: BLE001 - no capacity model in this build
        return None
    fn = getattr(capacity, "case_needs_gb", None)
    if fn is None:
        return None
    try:
        v = fn(case, quick=True)
    except Exception:  # noqa: BLE001
        return None
    return float(v) if isinstance(v, (int, float)) else None


FIT_FRACTION = 0.9      # a case is refused only when its estimate is above 0.9 x the GPU's total memory


MEMORY_DEFERRED = "does not fit this GPU (needs about {needs:.0f} GB, has {have:.0f} GB); runs on a larger GPU or in CI"


def deferred_verdict(n: int) -> str:
    return f"pass ({n} regression case{'s' if n != 1 else ''} deferred: too large for this GPU)"
