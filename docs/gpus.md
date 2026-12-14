# GPUs other than the H200

FluidCraft has two layers ([install.md](install.md)). The JAX reference layer runs on any GPU that JAX supports and
on a CPU. The CUDA layer is built for sm_90 by default and tested on H200. This page records what was measured on
two other GPUs and what decides where each part of the CUDA layer runs:

- an NVIDIA A40 (compute capability 8.6, 48 GB; the architecture of the GeForce RTX 30 series), Linux, driver 575;
- an NVIDIA GeForce RTX 5070 Ti Laptop GPU (compute capability 12.0, 12 GB; consumer Blackwell), Ubuntu 24.04 under
  WSL2 on Windows 11, driver 617.

Numbers are measured unless they are marked "arithmetic".

## What runs where

| GPU | Reference layer | CUDA layer, 2D parts | CUDA layer, 3D parts | Harness levels |
|---|---|---|---|---|
| H200 (sm_90), tier A | yes | yes | yes, streaming fine level | 0 to 3, every gate |
| A40 (sm_86), tier B, measured | yes | yes, see below | yes, generic fine level | 0 to 3; level 2 below |
| RTX 5070 Ti Laptop (sm_120), tier B, measured | yes | yes, see below | yes, generic fine level | 0 to 3: every device check passes; two catalogue cases need more than 12 GB |
| other GPUs with 99 KB of shared memory per block (sm_86, sm_89, sm_120: GeForce RTX 30, 40 and 50 series, A10, L4, L40) | not measured | not measured | the generic fine level (arithmetic: the same limit as the A40); not measured | not measured |
| A100 (sm_80, 163 KB per block) | not measured | not measured | float32 V-cycle streaming, float64 V-cycle generic (arithmetic: the sizes below); not measured | not measured |
| no NVIDIA GPU, tier C | yes, on the CPU | no | no | 0 and 1, and the reference-layer checks of 2 and 3 |

The 2D parts are `_fluidcraft_kernels` (BDIM mixing, advection, red-black smoother), `_fluidcraft_body2d` (swimmer
geometry and kinematics) and `_fluidcraft_step2d` (the 2D whole step, fixed and moving bodies, batched environments).
The 3D parts are `_fluidcraft_poisson3d` and `_fluidcraft_step3d`; the showcases, the level-2 compositions and the level-3 device checks use them.

## What decides: shared memory per block

The kernels use no instruction specific to sm_90 in their default paths. Two features of sm_90 appear: thread-block
clusters (an optional coarse-grid kernel of the 2D step, option `cluster`, off by default) and programmatic
dependent launch (option `pdl`). Both are compiled only for sm_90 and newer; on an older GPU `cluster` is refused
and `pdl` has no effect. All five extension modules compile for sm_86, sm_89, sm_90 and sm_120 with CUDA 12.9 and
with CUDA 13.5.

What decides is the dynamic shared memory one thread block may use: 232,448 bytes on the H200, 166,912 on the A100,
101,376 (99 KB) on the A40 and the GeForce RTX 30, 40 and 50 series. The 3D pressure solver (`cuda/poisson3d`, under every
3D module) streams planes of a 32 × 32 tile with halos through shared memory and registers these kernels when it is
built:

| Kernel of the 3D V-cycle | Dynamic shared memory per block (bytes) |
|---|---|
| `pre`, float32 / float64 cycle | 87,536 / 132,064 |
| `post`, float32 (two and three staging slots) / float64 | 120,416 and 162,688 / 189,632 |
| `dir`, float32 / float64 | 73,856 / 86,144 |
| `pre2` strips, float32 cycle (32 × 32 and 64 × 32) / float64 (32 × 16) | 96,032 to 221,472 / 123,456 |
| `post2` strips, float32 (32 × 32) / float64 (32 × 16) | 152,544 / 150,208 |

When the device allows less than the streaming kernels of the cycle precision need (163,104 bytes with their
static shared memory for the float32 V-cycle, 190,048 for float64), the solver takes its generic fine level
(`cuda/poisson3d/src/fine_fallback.cuh`): the same work per cell with global memory only, one launch per half-sweep, the same
arithmetic, sweep order, restriction and prolongation. The V-cycle equals the streaming one to rounding, and the
CG takes the same iterations as the reference layer (the checks below). The choice is made when a solver is built;
`describe()` names it (`fine=generic` or `fine=streaming`). `FLUIDCRAFT_POISSON3D_FALLBACK=1` forces the generic fine level
(to check it on an H200), `=0` never takes it. On the H200 the default build runs the same machine code as before:
of the 3D pressure solver's 124 functions none changed, and the 26 generic kernels were added (SASS comparison of
the default build against main, function by function).

The 2D parts ask the device for its limit. The red-black smoother and the advection kernels already chose a
smaller variant when a large one does not fit; the body kernels and the tile kernels of the 2D step now do the same
(the step's fused multigrid keeps fewer coefficients on chip, and runs its plain V-cycle when even the finest tile
does not fit). On the H200 nothing changes: 200 KB is below its limit.

## Tiers, the backend switch and memory

`fluidcraft.status()` and `fluidcraft.tier()` name the tier of an installation: **A**, the CUDA layer with machine
code for the GPU and the streaming 3D fine level (the H200); **B**, the CUDA layer with PTX that the driver compiles,
or with the generic 3D fine level (the A40, the GeForce RTX GPUs); **C**, the JAX reference layer only (no CUDA layer
or no NVIDIA GPU). `FLUIDCRAFT_BACKEND=reference` makes every CUDA extension module count as absent, so every path
takes the reference layer (tier C); `FLUIDCRAFT_BACKEND=cuda` keeps the default and makes `status()` say when the
CUDA layer cannot run. `fluidcraft.tier()` also gives `kernels`: `fast` when the 3D pressure solver takes its
streaming fine level here, `fallback` when it takes the generic one for either V-cycle precision, and `smem_optin`, the device's limit in bytes.
Certificates and gate reports record `kernels` beside the tier, the device and the backend.

Before a 3D object allocates, it compares an estimate of its device memory with the GPU's memory
(`fluidcraft.capacity.memory_fit`, `fluidcraft._status.memory_fit(cells, stage)`). It is refused only when the
estimate is clearly above the GPU's total memory (more than 0.9 of it), so that an estimate never stops a run that
fits; a refusal is `fluidcraft.capacity.DoesNotFit` ("does not fit this GPU: needs about X GB of GPU memory ..., this
GPU has Y GB") instead of an out-of-memory error. The estimate is a fixed part and the cells times the measured bytes
per cell of the path:

| Path | Bytes per stored cell, float32 / float64 V-cycle | How measured (RTX 5070 Ti Laptop) |
|---|---|---|
| `step3d_periodic` (3D step on the periodic box) | 511 / 542, and 1.6 GB fixed | slope between 64³ and 128³ |
| `step3d` (3D step with an immersed body) | no figure (no claim) | one grid only (I1 at 82, 4.7 million cells: 1,271 / 1,370, the fixed part included), an upper bound that would refuse 512³ on an H200 |
| `heat3d` (temperature with a frozen velocity, conjugate coefficients) | 1,831 / 1,906 | slope between 64³ and 128³ |
| `coldplate-hotspot-3d` (whole case, set-up included) | 2,842, and 35 MB fixed | 4 and 8 cells per channel |
| `chip-micropillars-3d` (whole case, set-up included) | 1,900 | 2,755 measured on one grid (4.2 million cells, allocator growth included); its H200 run with 67 million cells bounds it from above by about 2,200, its quick grid running out of 12 GB from below by about 1,400 |

Each figure is the free device memory before and after building the object (or setting up the case) and taking two
steps, in a fresh process; JAX's allocator, which grows in large regions and keeps what it took, makes the small
grids look dearer. A path without a figure (`step3d`, `rigid3d`, `deform3d`, `swim3d`) makes no claim.
Inside a case that its own check has cleared, the per-object checks are skipped. The rule can miss an out-of-memory
error elsewhere (the D2L benchmark at 256³ on the laptop needs 9.4 GiB in one allocation of its JAX
set-up).

## Test files on the two GPUs

Test files of the 2D parts, with the modules built for each GPU (`--arch native`):

| Test file | A40 (sm_86) | RTX 5070 Ti Laptop (sm_120) |
|---|---|---|
| `test_cuda_body2d.py`, `test_cuda_step2d_moving.py` (swimmer geometry, kinematics, moving bodies) | 40 of 40 pass | 40 of 40 pass |
| `test_cuda_step2d.py` (2D whole step: baseline, fused, hybrid, cluster paths) | 6 of 6 pass | 5 of 6 pass (`cluster`) |
| `test_cylinder_envs2d.py` (batched environments, reference and CUDA backends) | 13 of 13 pass | 13 of 13 pass |
| `test_cuda_kernels.py` (mixing, advection, smoother kernels) | 98 pass, 39 fail, 6 skipped | 98 pass, 39 fail, 6 skipped |

The failures of `test_cuda_kernels.py` are the tests that force one mover variant each and compare it bit for bit with
the others: the large pipe and pack variants need more than 99 KB per block and return "invalid configuration
argument"; the automatic choice, which the solvers use, falls back to a variant that fits and passes. The step's
`cluster` option (thread-block clusters, off by default) is refused on sm_86, where the step then runs its plain
V-cycle and the test passes, and does not launch on sm_120 ("cluster misconfiguration").

Test files of the 3D parts, on the generic fine level (the same counts on both GPUs):

| Test file | A40 (sm_86) and RTX 5070 Ti Laptop (sm_120) |
|---|---|
| `test_cuda_poisson3d.py`, `test_cuda_helmholtz3d.py`, `test_cuda_step3d_projection.py`, `test_live_coarse_cells.py`, `test_upload_order_3d.py` (3D pressure and Helmholtz solvers) | 38 pass, 1 skipped |
| `test_cuda_step3d.py`, `test_cuda_step3d_bounded.py`, `test_cuda_regions.py` (3D core, bounded domains, regions) | 41 of 41 pass |
| `test_cuda_heat3d.py`, `test_cuda_heat3d_coupled.py` (heat, passive and conjugate) | 13 of 13 pass |
| `test_cuda_rigid3d.py`, `test_cuda_deform3d.py`, `test_cuda_ib3d.py` (rigid and deforming bodies, immersed beams) | 16 of 16 pass |
| `test_cg_guard.py` | 12 pass, 3 skipped |

Each of these compares the device with the reference layer step by step or checks that a solve repeats bit for
bit. The skipped tests are those the generic fine level does not run: the test of the isolated streaming
`pre` kernel, and the three tests of a solver partitioned into slabs (`part`), which the generic fine level
refuses with a message. On the H200, with `FLUIDCRAFT_POISSON3D_FALLBACK=1`, the same files gave the same counts.

On several H200s the 3D core partitions the box into slabs along axis 0 (`PoissonGroup3D`, `FlowGroup3D`): the
two-GPU pressure solve is bitwise equal to the one-GPU solve (`tests/checks/multigpu_poisson3d.py` with
`FLUIDCRAFT_MG2_DEVICES="0 1"`), and `tests/benchmarks/multigpu_3d.py` times the partitioned steps. On fix512, a
512³ channel with a fixed sphere, the step ran at a parallel efficiency of 0.754 on two H200s and 0.50 on four
(time on one GPU over the number of GPUs times the time on them; the three timed segments of each run spread by 11%
to 13%).

## Timings

Wall-clock times. The H200 numbers are the catalogue's records (single runs); the others are one or two runs here.
Nanoseconds per cell-step are arithmetic (time / steps / cells).

| Measurement | H200 (record) | A40 | RTX 5070 Ti Laptop |
|---|---|---|---|
| `fluidcraft cost calibrate`: reference layer, 128³ periodic step, float64 (ns per cell-step) | 0.416 | 4.35 | 5.22, 5.58 |
| `certify taylor-green-abc --quick` (reference layer, compilation included) | 8.3 s | 10.1 s, 19.2 s | 5.9 s, 6.0 s |
| `certify schaefer-turek-2d --quick` | 63.5 s | 62.6 s, 101.7 s | 75.8 s, 66.5 s |
| `certify --spec --quick`, level-1 example (oscillating cylinder, Re 35, KC 1) | 17.1 s (the anchor's quick run) | | 19.7 s |
| 2D CUDA step, B10 CFD3 to t = 10 (catalogue `turek-hron-cfd-2d`), CG tolerance 1e-4: D/h 15.1, 384 × 64, 18,147 steps | 5.1 s (11.4 ns) | 11.8 s (26.6 ns) | 6.9 s (15.5 ns) |
| the same, D/h 30.2, 768 × 128, 36,293 steps | 18.0 s (5.05 ns) | 52.4 s (14.7 ns) | 39.6 s (11.1 ns) |
| the same, D/h 60.5, 1,536 × 256, 72,586 steps | 65.7 s (2.30 ns) | 308.5 s (10.8 ns) | 215.0 s (7.53 ns) |
| the same, D/h 121, 3,072 × 512, 145,171 steps | 298.4 s (1.31 ns) | 1,968.5 s (8.62 ns) | |
| 3D CUDA step, D2L (Taylor-Green, periodic, float64, adaptive time step, CG tolerance 1e-4, to t = 2), 128³, 44 steps: ns per cell-step, H200 streaming / generic fine level | 0.745 / 0.901 | 5.50 (generic) | 6.07 (generic) |
| the same, 256³, 92 steps | 0.449 / 0.602 | 4.52 (generic) | does not fit (12 GB) |
| 3D core, I1 quick (3D-1Z cylinder with the wall shift, central, 512 × 96 × 96): ns per cell-step, H200 streaming / generic | 6.34 / 5.54 | 27.98 (generic) | 33.85 (generic) |

The 2D CUDA timings come from `python -m tests.checks.step2d_lockstep K1L` with `FLUIDCRAFT_K1L_LEVEL` 0 to 3 and
`FLUIDCRAFT_K1L_VARIANTS=base_graph_f32_tail_pdl_tol1e-4`. The 2D step took 1.4 to 3.3 times its H200 time on the
laptop and 2.3 to 6.6 times on the A40, the ratio growing with the grid. The calibration factor against the H200
(10.4 on the A40, 12.5 to 13.4 on the laptop) describes a large float64 step; the quick certificates, small runs
dominated by launch latency and compilation, took 0.7 to 2.3 times their H200 time. Scaled by the calibration
factor, the H200 time of such a run overstates its time on these GPUs by up to that factor.

The 3D rows were measured with `python -m tests.checks.periodic_step3d D2L` (`FLUIDCRAFT_D2L_TEND=2`,
`FLUIDCRAFT_D2L_RUNS=<n>:adaptive:1:1e-4`) and `python -m tests.benchmarks.step_timing_3d I1 --case fix` with
`FLUIDCRAFT_I1_QUICK=1`, one run each on 2026-12-08; the H200's generic
column is the same build with `FLUIDCRAFT_POISSON3D_FALLBACK=1`. On the H200 the generic fine level costs 21 to 34% on the
3D step and was 13% faster on the I1 quick run (one run each). The 3D step on the generic fine level took 7.4 (128³) and
10.1 (256³) times its streaming H200 time on the A40 and 8.2 on the laptop at 128³; the 3D core of I1 4.4 and 5.3
times. The D2L run at 256³ stops on the laptop with JAX out of memory (9.38 GiB in its set-up). For the 3D CUDA layer
the calibration factor (10.4 on the A40, 12.5 to 13.4 on the laptop) matches the large 3D step on the A40 and
overstates the smaller runs by up to a factor of 2.5.

Installation on the laptop from the exported tree with a cold pip cache (32 CPU threads): `pip install jax scipy`
12.0 s, `pip install -e ".[dev]"` 5.8 s, `pip install "jax[cuda12]"` 106.8 s (the reference layer on the GPU is
ready here, after about 2 minutes), `pip install -e ".[cuda,dev]"` 6.1 s, the CUDA 13 compiler wheels 5.8 s,
`cuda/install.sh --arch native` 191.4 s, of which CMake's configuration took 131 s; about 5.5 minutes in all. On an
H200 node with 12 CPU cores the build took 95 s ([install.md](install.md)).

## Harness levels

At the levels of [harness.md](harness.md), with the 3D parts on the generic fine level:

| Level | What ran | Result |
|---|---|---|
| 0 | `list`, `info`, `advise`, `cost calibrate`, `certify --quick` of catalogue cases (both GPUs) | the 2D quick certificates pass (times above); on the laptop the 3D quick certificates of `cube-natural-convection-3d` (21 s), `eel-3d` (10 s), `sphere-re100-3d` (132 s), `taylor-green-re1600-3d` (4 s) and `schaefer-turek-3d-1z` pass; `chip-micropillars-3d` and `coldplate-hotspot-3d` need more than its 12 GB (below) |
| 1 | `certify --spec --quick` and `gate --scope spec` on a copy of the level-1 example `cases/oscillating-cylinder-re35` (laptop) | certificate pass; gate pass (10 pass, 0 fail, 10 n/a) in 65 s |
| 2 | `compose gate --judge-commit main` on a heated sphere in a closed box (28³, temperature coupled to the flow by buoyancy) | A40 without `--regress`: manifest, recipe, lockstep (20 steps, iterations equal), repeat (bitwise), invariants and isolation pass, regression n/a, verdict `incomplete` (67 s); laptop with `--regress`: the same six pass (lockstep u 9.1e-16, φ 1.3e-14, T 1.6e-15), the four affected test files pass, of the three affected catalogue cases `cube-natural-convection-3d` passes and the two below run out of memory, verdict `fail` |
| 3 | `operator freeze weno3`, then `operator gate weno3` with the reference and device stages and `--regress quick` (laptop) | every `cuda.lockstep` check (right-hand side and six steps on two boxes, a held-out seed each: u within 1.3e-15, iterations equal) and every `cuda.determinism` check passes; 38 pass, 1 n/a, 1 fail: a held-out order check of the reference layer (L∞ order 2.23 on a randomly drawn 3D field against [1.85, 2.15]); 1,555 s |

A level-1 change runs in full on these GPUs, and the device checks of levels 2 and 3 run on the generic fine level.
Two catalogue cases that a level-2 regression runs need a larger GPU: `coldplate-hotspot-3d` (about 92 GB at its finest
quick grid, 32 cells per channel; 12.5 GB at 16) and `chip-micropillars-3d` (about 15 GB at its quick grid). Their
memory, set-up included, was measured on small grids (`fluidcraft.capacity.CASE_MEMORY`); each grid is now checked
before its set-up, a grid whose estimate is above 0.9 of the GPU's total memory is refused with "does not fit this
GPU: needs about X GB ..., this GPU has Y GB", and the report records it (`report["refused"]`, with `reason`
`"memory"`, `needs_gb`, `have_gb`, the total).
`fluidcraft.capacity.case_needs_gb(case)` gives the same estimate for a case's largest grid.

## Building the CUDA layer for another GPU

`cuda/install.sh --arch native` builds for the GPUs that `nvidia-smi` reports (`--arch "86;120"` names them);
without `--arch` the build is for sm_90, as before. `cmake --install` writes the architectures into
`fluidcraft-cuda-archs.txt` beside the modules, and `fluidcraft.status()` compares them with the GPUs it finds:
machine code for the GPU, PTX that the driver compiles at first use (a build for sm_90 carries compute_90 PTX, which
an sm_120 GPU can compile; an sm_86 or sm_89 GPU cannot), or no code for it. The default build, made with CUDA 12.9,
ran on the laptop this way: `test_cuda_step2d.py` and `test_cuda_body2d.py` gave the same results as the build for
sm_120 (38 pass, the `cluster` test fails), in 137 s on the first run, which filled the driver's cache with 52 MB of
compiled code, and 127 s afterwards, the time of the sm_120 build.

The CUDA toolkit can come from PyPI. The CUDA 12 wheels carry `ptxas` but no `nvcc`; the CUDA 13 wheels carry the
whole compiler, and `cuda/install.sh` uses them when no `nvcc` is on `PATH`. In the environment of
[install.md](install.md), section 1:

```
uv pip install "jax[cuda12]==0.12.0.1"
uv pip install -e ".[cuda,dev]"
uv pip install "nvidia-cuda-nvcc>=13,<14" "nvidia-nvvm>=13,<14" "nvidia-cuda-crt>=13,<14" \
               "nvidia-cuda-runtime>=13,<14" "nvidia-cuda-cccl>=13,<14"
cuda/install.sh --arch native
```

This installs the newest CUDA 13 compiler (13.5 here). Machine code for the GPU (`--arch native`) ran with a driver
that reports CUDA 13.4; PTX from that compiler did not ("the provided PTX was compiled with an unsupported
toolchain"), because the driver compiles PTX only from toolkits no newer than itself. To rely on PTX, install the
compiler wheels of the version `nvidia-smi` reports, for example `"nvidia-cuda-nvcc==13.4.*"`.

The build also needs a C++ compiler (GCC 13.3 on the laptop) and the C headers of the Python that runs FluidCraft
(`Python.h`): on Ubuntu the package `python3-dev`, or a Python from python.org, uv or conda, which ship them. uv makes the
environment itself; with pip, the system Python of Ubuntu 24.04 also needs the package `python3-venv`. The modules link the CUDA
runtime statically; modules built with the CUDA 13.5 compiler ran beside `jax[cuda12]` in the same process.
