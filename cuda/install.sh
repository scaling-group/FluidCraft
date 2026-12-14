#!/usr/bin/env bash
# Build the CUDA extension modules of FluidCraft, install them into one folder and put that folder on the
# Python path of the chosen interpreter (a .pth file in its site-packages). See docs/install.md.
#
#   cuda/install.sh [--python PY] [--arch LIST] [--build DIR] [--prefix DIR] [--jobs N] [--extra DIR] [--no-pth]
#                   [--dry-run]
#
#   --python PY    the Python that runs FluidCraft (default: python3 on PATH); it needs jax, nanobind, cmake, ninja
#                  (uv pip install -e ".[cuda]")
#   --arch LIST    GPU architectures (CMAKE_CUDA_ARCHITECTURES): 90 (default), native (the GPUs of this machine),
#                  or a list such as "86;120"; docs/gpus.md says what was measured where
#   --build DIR    the CMake build tree (default: <repo>/build/cuda)
#   --prefix DIR   where the modules go (default: <repo>/build/fluidcraft-ext)
#   --jobs N       parallel build jobs (default: the CPUs granted to the job, else the CPUs of the machine)
#   --extra DIR    a further CMake source folder built against these targets (FLUIDCRAFT_EXTRA_DIRS; repeatable)
#   --no-pth       do not write fluidcraft-ext.pth; put the prefix on PYTHONPATH yourself
#   --dry-run      print the commands, run nothing
#
# Recorded toolchain: Linux x86_64, CUDA 12.9, GCC 13.1, CMake and Ninja from pip, nanobind 3.1, JAX 0.12.0.1.
# By default the kernels are compiled for sm_90 (built for sm_90, tested on H200); --arch chooses others.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/.." && pwd)
py=${PYTHON:-python3}
build="$repo/build/cuda"
prefix="$repo/build/fluidcraft-ext"
# CPUs granted by a batch scheduler when it says so, otherwise the CPUs of the machine
jobs=${PBS_NCPUS:-${SLURM_CPUS_PER_TASK:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}}
extra=
arch=90
pth=1
dry=0

while [ $# -gt 0 ]; do
    case "$1" in
        --python) py=$2; shift 2 ;;
        --arch) arch=$2; shift 2 ;;
        --build) build=$2; shift 2 ;;
        --prefix) prefix=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        --extra) extra="${extra:+$extra;}$(cd "$2" && pwd)"; shift 2 ;;
        --no-pth) pth=0; shift ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "install.sh: unknown argument $1 (see --help)" >&2; exit 2 ;;
    esac
done

run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    if [ "$dry" = 0 ]; then
        "$@"
    fi
}

note() { echo "install.sh: $*" >&2; }

# Checks (warnings in a dry run).
fail=0
check() {
    if [ "$dry" = 1 ]; then note "warning: $*"; else note "error: $*"; fail=1; fi
}
[ "$(uname -s)" = Linux ] || check "the CUDA layer is built on Linux (found $(uname -s))"
case "$(uname -m)" in x86_64|aarch64) ;; *) check "the CUDA layer is built on x86_64 or aarch64 (found $(uname -m))" ;; esac
command -v "$py" >/dev/null 2>&1 || check "Python '$py' not found (use --python)"
# No nvcc on PATH: the CUDA 13 compiler of the pip wheels (nvidia-cuda-nvcc, nvidia-nvvm, nvidia-cuda-crt,
# nvidia-cuda-runtime, nvidia-cuda-cccl; docs/gpus.md) in the chosen Python's environment, when it is there.
if ! command -v nvcc >/dev/null 2>&1 && command -v "$py" >/dev/null 2>&1; then
    cu=$("$py" -c "import nvidia, os; print(next((os.path.join(p, 'cu13') for p in nvidia.__path__
                   if os.path.exists(os.path.join(p, 'cu13', 'bin', 'nvcc'))), ''))" 2>/dev/null || true)
    if [ -n "${cu:-}" ]; then
        note "nvcc of the pip wheels: $cu/bin/nvcc"
        export PATH="$cu/bin:$PATH" CUDAToolkit_ROOT="$cu"
        # CMake's FindCUDAToolkit looks for the unversioned libcudart.so, which the wheel does not carry
        [ -e "$cu/lib/libcudart.so" ] || run ln -s libcudart.so.13 "$cu/lib/libcudart.so"
    fi
fi
command -v nvcc >/dev/null 2>&1 ||
    check "nvcc not on PATH: install the CUDA toolkit (recorded: 12.9) or load its module, or uv pip install the CUDA 13 compiler wheels (docs/gpus.md)"
if command -v "$py" >/dev/null 2>&1; then
    "$py" -c "import os, sysconfig; assert os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))" \
        >/dev/null 2>&1 ||
        check "$py has no C headers (Python.h): install them (Ubuntu: python3-dev) or use a Python that has them"
    "$py" -c "import jax, nanobind" >/dev/null 2>&1 ||
        check "$py cannot import jax and nanobind: uv pip install -e \".[cuda]\" (and jax[cuda12] for the GPU)"
    "$py" -c "import cmake, ninja" >/dev/null 2>&1 || command -v cmake >/dev/null 2>&1 ||
        check "no CMake: uv pip install -e \".[cuda]\" installs cmake and ninja"
fi
[ "$fail" = 0 ] || exit 1

# CMake and Ninja: the ones on PATH, else the pip packages of the chosen Python.
cmake_cmd=(cmake)
if ! command -v cmake >/dev/null 2>&1; then
    cmake_cmd=("$("$py" -c "import cmake, os; print(os.path.join(cmake.CMAKE_BIN_DIR, 'cmake'))" 2>/dev/null || echo cmake)")
fi
gen=()
if command -v ninja >/dev/null 2>&1 || "$py" -c "import ninja" >/dev/null 2>&1; then
    gen=(-G Ninja)
    if ! command -v ninja >/dev/null 2>&1; then
        ninja_bin=$("$py" -c "import ninja, os; print(os.path.join(ninja.BIN_DIR, 'ninja'))" 2>/dev/null || true)
        [ -n "${ninja_bin:-}" ] && gen+=(-DCMAKE_MAKE_PROGRAM="$ninja_bin")
    fi
fi
py_exe=$(command -v "$py" || echo "$py")

# --arch native: the compute capabilities that nvidia-smi reports (12.0 -> 120), so that the list written beside
# the modules names them; without nvidia-smi, CMake's own detection decides.
if [ "$arch" = native ] && command -v nvidia-smi >/dev/null 2>&1; then
    # a failing nvidia-smi, or output that is no capability, leaves the choice to CMake instead of ending the script
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | grep -E '^[0-9]+$' |
        sort -u | paste -sd ';' -) || caps=""
    if [ -n "$caps" ]; then
        note "--arch native: $caps (nvidia-smi)"
        arch=$caps
    fi
fi

run "${cmake_cmd[@]}" -S "$repo/cuda" -B "$build" ${gen[@]+"${gen[@]}"} -DPython_EXECUTABLE="$py_exe" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" -DFLUIDCRAFT_WITH_STEP2D=ON -DFLUIDCRAFT_WITH_BODY2D=ON -DFLUIDCRAFT_EXTRA_DIRS="$extra"
run "${cmake_cmd[@]}" --build "$build" -j "$jobs"
run "${cmake_cmd[@]}" --install "$build" --prefix "$prefix"

if [ "$pth" = 1 ]; then
    site=$("$py" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])" 2>/dev/null || echo "<site-packages>")
    echo "+ echo $prefix > $site/fluidcraft-ext.pth"
    if [ "$dry" = 0 ]; then
        printf '%s\n' "$prefix" > "$site/fluidcraft-ext.pth"
    fi
else
    note "add $prefix to PYTHONPATH to use the modules"
fi

if [ "$dry" = 0 ]; then
    "$py" -c "import fluidcraft; fluidcraft.status()"
fi
