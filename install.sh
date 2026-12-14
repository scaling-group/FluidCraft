#!/usr/bin/env bash
# Install FluidCraft on this machine in one command:
#
#   ./install.sh [--python PY] [--venv DIR] [--no-cuda] [--arch LIST] [--dry-run]
#
# Packages are installed with uv (https://docs.astral.sh/uv/) when it is on PATH, otherwise with pip.
#
# 1. The Python environment: the active virtual or conda environment if there is one, otherwise a new one in .venv
#    (made with --python, default python3; Python 3.12 or newer).
# 2. The reference layer: `uv pip install -e .` (JAX, NumPy, SciPy, pydantic).
# 3. On Linux (x86_64 or aarch64) with an NVIDIA GPU (nvidia-smi answers): JAX's GPU build for the toolkit's CUDA
#    major version (jax[cuda12] or jax[cuda13]), the build tools (the `cuda` extra) and the CUDA layer, built for the
#    GPUs of this machine (cuda/install.sh --arch native); nvcc is also looked for in /usr/local/cuda*.
#    When the CUDA toolchain is missing (CUDA toolkit with nvcc, a GCC nvcc accepts, Python headers), the script says what
#    is missing and where the install guide is, and keeps the reference layer. It installs no system packages.
# 4. A one-line summary of what this installation runs.
#
#   --python PY   the Python that makes the new environment (default: python3)
#   --venv DIR    the environment to make when none is active (default: .venv in the repository)
#   --no-cuda     stop after the reference layer, also when a GPU is present
#   --arch LIST   GPU architectures of the CUDA layer (default: native, the GPUs of this machine)
#   --dry-run     print the steps, change nothing
#
# docs/install.md gives the steps one by one, the tested versions and what each GPU runs.

set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
base_py=${PYTHON:-python3}
venv="$repo/.venv"
cuda=auto
arch=native
dry=0
jax_version="0.12.0.1"

while [ $# -gt 0 ]; do
    case "$1" in
        --python) base_py=$2; shift 2 ;;
        --venv) venv=$2; shift 2 ;;
        --no-cuda) cuda=off; shift ;;
        --arch) arch=$2; shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "install.sh: unknown argument $1 (see --help)" >&2; exit 2 ;;
    esac
done

say() { echo "==> $*"; }
note() { echo "    $*"; }
run() {
    printf '    +'
    printf ' %q' "$@"
    printf '\n'
    if [ "$dry" = 0 ]; then
        "$@"
    fi
}

# uv when it is on PATH, otherwise pip of the environment's own Python
if command -v uv >/dev/null 2>&1; then
    installer=uv
    add() { run uv pip install --quiet --python "$py" "$@"; }
else
    installer=pip
    add() { run "$py" -m pip install --quiet "$@"; }
fi

# --------------------------------------------------------------------------------------------- 1. environment
if [ -n "${VIRTUAL_ENV:-}" ]; then
    py="$VIRTUAL_ENV/bin/python"
    say "Python environment: the active one ($VIRTUAL_ENV)"
    made=0
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    py="$CONDA_PREFIX/bin/python"
    say "Python environment: the active conda environment ($CONDA_PREFIX)"
    made=0
else
    command -v "$base_py" >/dev/null 2>&1 || { echo "install.sh: '$base_py' not found; install Python 3.12 or newer, or pass --python" >&2; exit 1; }
    "$base_py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' ||
        { echo "install.sh: $("$base_py" -V 2>&1) is too old; FluidCraft needs Python 3.12 or newer (--python)" >&2; exit 1; }
    say "Python environment: a new one in $venv ($("$base_py" -V 2>&1))"
    # a half-made environment is removed only when it is the default one inside the repository
    clean() { if [ "$venv" = "$repo/.venv" ]; then rm -rf "$venv"; fi; }
    if [ ! -x "$venv/bin/python" ] ||
       { [ "$installer" = pip ] && ! "$venv/bin/python" -m pip --version >/dev/null 2>&1; }; then
        clean
        if [ "$installer" = uv ]; then
            # uv makes the environment itself, also where the system Python has no venv module
            run uv venv --quiet --python "$base_py" "$venv"
        elif ! run "$base_py" -m venv "$venv" >/dev/null 2>&1; then
            clean
            ver=$("$base_py" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
            echo "install.sh: $base_py cannot make a virtual environment (its venv module is missing)." >&2
            echo "  Install uv (curl -LsSf https://astral.sh/uv/install.sh | sh) or the venv module (Debian/Ubuntu:" >&2
            echo "  sudo apt install python$ver-venv), or activate an environment of your own, then run ./install.sh again." >&2
            exit 1
        fi
    fi
    py="$venv/bin/python"
    made=1
fi

# ------------------------------------------------------------------------------------------ 2. reference layer
say "Reference layer (JAX), installed with $installer"
if [ "$installer" = pip ]; then run "$py" -m pip install --quiet --upgrade pip; fi
add "jax==$jax_version"
add -e "$repo"

# ----------------------------------------------------------------------------------------------- 3. CUDA layer
gpu=""
platform="$(uname -s) $(uname -m)"
cuda_state="not built (no NVIDIA GPU found)"
if [ "$cuda" = off ]; then
    cuda_state="not built (--no-cuda)"
elif command -v nvidia-smi >/dev/null 2>&1; then
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
    case "$platform" in
        "Linux x86_64"|"Linux aarch64") ;;
        *) [ -n "$gpu" ] && cuda_state="not built (the CUDA layer is built on Linux x86_64 or aarch64; this is $platform)"
           gpu="" ;;
    esac
fi
if [ -n "$gpu" ]; then
    say "CUDA layer for $gpu ($platform)"
    # nvcc: on PATH, else the toolkit in its usual place (/usr/local/cuda, then the newest /usr/local/cuda-*)
    if ! command -v nvcc >/dev/null 2>&1; then
        for d in /usr/local/cuda $(ls -d /usr/local/cuda-* 2>/dev/null | sort -V -r); do
            if [ -x "$d/bin/nvcc" ]; then
                export PATH="$d/bin:$PATH"
                note "nvcc: $d/bin/nvcc (not on PATH; added for this install)"
                break
            fi
        done
    fi
    # JAX's GPU build for the CUDA major version of the toolkit (the driver's when there is no toolkit)
    cmaj=$( (nvcc --version 2>/dev/null || true) | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -1)
    [ -n "$cmaj" ] || cmaj=$( (nvidia-smi 2>/dev/null || true) | sed -n 's/.*CUDA Version: *\([0-9]*\)\..*/\1/p' | head -1)
    jax_cuda=cuda12
    if [ -n "$cmaj" ] && [ "$cmaj" -ge 13 ]; then jax_cuda=cuda13; fi
    add "jax[$jax_cuda]==$jax_version"
    add -e "$repo[cuda]"
    # what cuda/install.sh cannot report until it fails: the host compiler nvcc 12 accepts (GCC up to 13)
    missing=()
    command -v nvcc >/dev/null 2>&1 || "$py" -c "import nvidia, os; import sys; sys.exit(0 if any(os.path.exists(os.path.join(p, 'cu13', 'bin', 'nvcc')) for p in nvidia.__path__) else 1)" >/dev/null 2>&1 ||
        missing+=("the CUDA toolkit (nvcc, CUDA 12.9 or 13)")
    if command -v gcc >/dev/null 2>&1; then
        gmaj=$(gcc -dumpversion 2>/dev/null | cut -d. -f1)
        if [ -n "$gmaj" ] && [ "$gmaj" -gt 13 ]; then
            if command -v g++-13 >/dev/null 2>&1; then
                export CUDAHOSTCXX="${CUDAHOSTCXX:-$(command -v g++-13)}"
                note "host compiler for nvcc: $CUDAHOSTCXX (the default GCC $gmaj is newer than nvcc 12 accepts)"
            elif (nvcc --version 2>/dev/null || true) | grep -q "release 12"; then
                missing+=("GCC 13 (found GCC $gmaj; nvcc 12 needs GCC 13 or older)")
            fi
        fi
    else
        missing+=("a C++ compiler (GCC 13)")
    fi
    "$py" -c "import os, sysconfig; assert os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))" \
        >/dev/null 2>&1 || missing+=("the Python headers (Ubuntu: python3-dev)")
    if [ ${#missing[@]} -gt 0 ] && [ "$dry" = 0 ]; then
        cuda_state="not built: missing $(IFS=';'; echo "${missing[*]}" | sed 's/;/, /g'); see docs/install.md section 2"
        note "the CUDA layer needs ${missing[*]}"
        note "the reference layer is installed; after installing these, run ./install.sh again (docs/install.md, section 2)"
    else
        extra=()
        [ "$dry" = 1 ] && extra=(--dry-run)
        if run "$repo/cuda/install.sh" --python "$py" --arch "$arch" ${extra[@]+"${extra[@]}"}; then
            cuda_state="built"
        else
            cuda_state="build failed (see the messages above; docs/install.md section 2)"
            note "the reference layer is installed and works without the CUDA layer"
        fi
    fi
fi

# ---------------------------------------------------------------------------------------------- 4. the command
if [ "$made" = 1 ] && [ "$dry" = 0 ]; then
    # put `fluidcraft` on PATH without activating the environment, when ~/.local/bin is on PATH
    bin="$HOME/.local/bin"
    case ":$PATH:" in
        *":$bin:"*) mkdir -p "$bin"; ln -sf "$venv/bin/fluidcraft" "$bin/fluidcraft"; on_path=1 ;;
        *) on_path=0 ;;
    esac
fi

# ------------------------------------------------------------------------------------------------- 5. summary
say "Done"
if [ "$dry" = 1 ]; then
    note "(dry run: nothing was changed)"
    exit 0
fi
"$py" - "$cuda_state" <<'EOF'
import sys
import fluidcraft
st = fluidcraft.status(show=False)
cl = st["cuda_layer"]
smi = st["gpus"].get("nvidia_smi") or []
gpu = ", ".join(sorted({g.get("name", "GPU") for g in smi})) if smi else "no NVIDIA GPU"
if cl.get("ready"):
    layer = f"reference layer and CUDA layer ({len(cl['loaded'])} modules) on {gpu}"
else:
    layer = f"reference layer (JAX {st['jax']['version']}, backend {st['jax']['backend']}); CUDA layer {sys.argv[1]}"
print(f"    FluidCraft {st['fluidcraft']}: {layer}")
EOF
if [ "$made" = 1 ]; then
    if [ "${on_path:-0}" = 1 ]; then
        note "the command 'fluidcraft' is ready (linked into ~/.local/bin); next: fluidcraft session"
    else
        note "activate the environment first: . $venv/bin/activate   then: fluidcraft session"
    fi
else
    note "next: fluidcraft session"
fi
