# Installing FluidCraft

FluidCraft has two layers:

- the **reference layer** (`fluidcraft.ref`, with the validation cases in `fluidcraft.cases`): pure JAX, installed
  with [uv](https://docs.astral.sh/uv/);
- the **CUDA layer** (`fluidcraft.cuda`, `fluidcraft.cuda.kernels`): eight Python extension modules built from `cuda/` with
  CMake. The CUDA layer is built for sm_90 by default and tested on H200; [gpus.md](gpus.md) records what runs on
  other GPUs.

Tested versions: JAX 0.12.0.1 (jaxlib, `jax-cuda12-plugin` and `jax-cuda12-pjrt` 0.12.0.1), NumPy 2.5, SciPy 1.18,
Python 3.13; for the CUDA layer Linux x86_64, CUDA toolkit 12.9, GCC 13.1, CMake 4.4 and Ninja 1.13 from PyPI,
nanobind 3.1.

In one command, from the repository root: `./install.sh` does sections 1 and 2 for this machine (the active Python
environment or a new `.venv`; the CUDA layer when an NVIDIA GPU answers; `--no-cuda`, `--arch`, `--venv`,
`--python`, `--dry-run`); it installs with uv when uv is on `PATH`, otherwise with pip. The sections below are the
same steps one by one. uv installs in one line: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

## 1. Reference layer (any machine with JAX)

```
git clone <repository> fluidcraft && cd fluidcraft
uv venv && . .venv/bin/activate
uv pip install "jax==0.12.0.1" scipy
uv pip install -e ".[dev]"
python -c "import fluidcraft; fluidcraft.status()"
```

On a machine without a GPU the report lists the five extension modules as `not found`, no GPU and the
JAX backend `cpu`, and ends with these notes (the first one only while float64 is off, as in a fresh Python):

```
Notes
  - float64 is off in this process: the reference layer is verified in float64, and the bench entry points and the tests turn it on; in a script of your own call jax.config.update('jax_enable_x64', True) before creating arrays
  - no CUDA GPU found (JAX backend: cpu): the CUDA layer needs an NVIDIA GPU (built for sm_90 by default; docs/gpus.md lists what was measured on GPUs other than the H200); the JAX reference layer (fluidcraft.ref) runs here
  - no CUDA extension module found on sys.path: build and install them with cuda/install.sh (docs/install.md); the JAX reference layer does not need them
```

`fluidcraft.status()` returns the same information as a dict (`status(show=False)` returns it without printing).

## 2. CUDA layer (Linux x86_64 or aarch64, NVIDIA GPU)

Built and run from a fresh clone with `./install.sh` on Ubuntu 24.04 under WSL2 with an RTX 4090 (CUDA 12.9 from
NVIDIA's WSL repository, GCC 13, Python 3.12; all eight modules for sm_89; `fluidcraft certify eel-3d --quick`
passes). Also built and run on Linux aarch64: an NVIDIA DGX Spark (GB10, compute capability 12.1) with CUDA 13.0, GCC 13 and
Python 3.12, from a fresh clone with `./install.sh` (JAX's `cuda13` build, all eight modules built for sm_121, the 3D
parts on the generic fine level; `fluidcraft certify eel-3d --quick` passes).

Prerequisites: an NVIDIA driver for CUDA 12, the CUDA 12 toolkit (`nvcc` on `PATH`; 12.9 tested; the CUDA 13
compiler from PyPI also builds the modules, see [gpus.md](gpus.md)) and GCC 13 (13.1 tested). Then, in the
environment of section 1:

```
uv pip install "jax[cuda12]==0.12.0.1"
uv pip install -e ".[cuda,dev]"       # nanobind, cmake, ninja
cuda/install.sh                       # configure, build, install, write the .pth file, print the status
```

`cuda/install.sh` runs

```
cmake -S cuda -B build/cuda -G Ninja -DPython_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=90 -DFLUIDCRAFT_WITH_STEP2D=ON -DFLUIDCRAFT_WITH_BODY2D=ON -DFLUIDCRAFT_EXTRA_DIRS=
cmake --build build/cuda -j <cpus>
cmake --install build/cuda --prefix build/fluidcraft-ext
```

and writes `fluidcraft-ext.pth` (one line: the absolute path of `build/fluidcraft-ext`) into the environment's
site-packages, so that every Python of this environment finds the modules. Options: `--python`, `--build`,
`--prefix`, `--jobs`, `--extra` (a further CMake source folder built against these targets), `--no-pth` (then put the prefix on `PYTHONPATH` yourself), `--dry-run` (print
the commands only), `--arch` (the GPU architectures: `native` for the GPUs of this machine, or a list such as
`"86;120"`; default 90; see [gpus.md](gpus.md)). The install step copies the modules into one folder, with
`fluidcraft-cuda-archs.txt` naming the architectures; they link the CUDA runtime statically and
need nothing else beside them. A build serves one Python minor version (the modules use nanobind's per-version ABI):
after changing Python, run `cuda/install.sh` again.

The modules, the Python modules that load them and the CMake options that build them:

| Extension module | Loaded by | CMake option (default) |
|---|---|---|
| `_fluidcraft_kernels` | `fluidcraft.cuda.kernels` | every configuration |
| `_fluidcraft_body2d` | `fluidcraft.cuda.body2d` | `FLUIDCRAFT_WITH_BODY2D` (ON) |
| `_fluidcraft_step2d` | `fluidcraft.cuda.step2d` | `FLUIDCRAFT_WITH_STEP2D` (ON; needs BODY2D) |
| `_fluidcraft_poisson3d` | `fluidcraft.cuda.poisson3d`, `helmholtz3d` | `FLUIDCRAFT_WITH_POISSON3D` (ON) |
| `_fluidcraft_step3d` | `fluidcraft.cuda.step3d`, `heat3d`, `deform3d`, `rigid3d`, `swim3d`, `ib3d` | `FLUIDCRAFT_WITH_STEP3D` (ON; needs POISSON3D) |

Each module is imported when first used. A module that does not import counts as absent: the classes that need it
raise a short `RuntimeError`, and the tests that need it are skipped. `fluidcraft.status()` tells the cases apart: a
module that is **not found** (not built, or its folder not on `sys.path`; the report names the CMake option) and one
that is found but **failed** to load (the loader's error is shown, for example a build for another Python). It also
compares the architectures the modules were built for with each GPU: machine code for it, PTX that the driver
compiles at first use, or no code for it (then it names `cuda/install.sh --arch native`).

After `cuda/install.sh` on an H200 (the modules found through the `.pth` file; the install folder is shortened to
`<prefix>` and the GPU's identifier to `<uuid>`), the report reads (printed from a process that had turned float64 on; a fresh Python reports "float64 off"
and adds the note shown above):

```
fluidcraft 0.0.1  (Python 3.13.15, Linux x86_64)
JAX 0.12.0.1 (jaxlib 0.12.0.1), backend gpu, float64 on
  devices: cuda:0
  environment: XLA_PYTHON_CLIENT_PREALLOCATE=false, CUDA_VISIBLE_DEVICES=<uuid>
GPUs
  JAX gpu 0: NVIDIA H200, compute capability 9.0, JAX memory limit 107370 MiB
  nvidia-smi 0: NVIDIA H200, compute capability 9.0, 143771 MiB, driver 595.112.07
CUDA extension modules
  _fluidcraft_kernels    loaded     <prefix>/_fluidcraft_kernels.cpython-313-x86_64-linux-gnu.so
  _fluidcraft_step2d     loaded     <prefix>/_fluidcraft_step2d.cpython-313-x86_64-linux-gnu.so
  _fluidcraft_body2d     loaded     <prefix>/_fluidcraft_body2d.cpython-313-x86_64-linux-gnu.so
  _fluidcraft_poisson3d  loaded     <prefix>/_fluidcraft_poisson3d.cpython-313-x86_64-linux-gnu.so
  _fluidcraft_step3d     loaded     <prefix>/_fluidcraft_step3d.cpython-313-x86_64-linux-gnu.so
Tier A: NVIDIA H200, CUDA layer runs, the fast 3D kernels
Reference layer (fluidcraft.ref): imports.  CUDA layer: ready (5 of 5 modules loaded, GPU sm_90)
```

On that node the build took 94 s with 12 CPU cores, and `python -m tests.checks.periodic_step3d D2 --quick` passed (three
32³ cases against the reference layer, velocity and pressure within 7e-15 relative, repeats bitwise identical).

## 3. Two settings to know

- **float64.** The reference layer is verified in double precision. `import fluidcraft` leaves JAX's default
  (float32) alone; the case modules and the test suite turn float64 on. In a script of your own:
  `import jax; jax.config.update("jax_enable_x64", True)` before creating arrays.
- **GPU memory.** By default JAX takes most of the GPU's memory when it starts. The CUDA layer allocates its own
  memory beside JAX's, so set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before Python starts, as every recorded run did
  (the largest showcase runs also set `XLA_PYTHON_CLIENT_ALLOCATOR=platform`). `fluidcraft.status()` points this out
  when it is not set.

## 4. Checking the installation

```
pytest tests/suite/test_status.py tests/suite/test_showcases.py      # seconds, on a CPU
python -m tests.checks.periodic_step3d D2 --quick                 # CUDA layer: three 32^3 cases against the reference layer
pytest tests/suite                                             # the full suite
```

The full suite with all eight modules built took 2.57 hours on one H200. On a machine without the CUDA layer the
tests that need it are skipped with the reason.
