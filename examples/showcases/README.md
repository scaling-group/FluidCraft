# Showcases

Three showcases of unsteady flow: a left heart whose wall moves with MRI data, water cooling through silicon
micropillars on a heated die (flow and heat in fluid and silicon together), and freely swimming 3D eels (one eel,
and two in line) whose motion follows from the fluid's load. Each folder has a launcher that runs the case with the
settings of the recorded runs and then computes the headline table with the table script beside it. The headline
numbers, times per step and GPU-hours come from those recorded runs, on one NVIDIA H200 each. Three kinds of number
come from other runs, each named where it is used: the GPU memory of the chip and of the tandem eels (short runs of
the same configurations made to measure it), the GPU memory of the eel at L/h 256 (measured with the earlier moving-body step on
the same grid), and the effect of the box height on the eel's speed (one comparison at L/h 64).

| Showcase | Solver path | Launcher | Table script |
|---|---|---|---|
| Heart | 3D core, deforming body (`fluidcraft.cuda.deform3d`, `_fluidcraft_step3d`) | `heart/run.py`, data by `heart/fetch_data.py` | `examples/showcases/heart/table.py` |
| Chip cooling | 3D core, flow (`fluidcraft.cuda.step3d`) and conjugate heat (`fluidcraft.cuda.heat3d`) | `chip/run.py` | `examples/showcases/chip/table.py` |
| Fish, single eel | 3D core, self-propelled swimmer (`fluidcraft.cuda.swim3d`) | `fish/run_eel.py` | `examples/showcases/fish/table_eel.py` |
| Fish, tandem eels | 3D core, self-propelled swimmers (`fluidcraft.cuda.swim3d`) | `fish/run_tandem.py` | `examples/showcases/fish/table_tandem.py` |

## Running them

Install the package and build the CUDA layer first (`docs/install.md`); `fluidcraft.status()` shows what loads. The
CUDA layer is built for sm_90 and tested on H200. Every launcher takes `--out <folder>`, prints and runs its steps,
writes `launch.txt` into the output folder, and accepts:

- `--dry-run`: print the commands with their environment variables and run nothing;
- `--quick`: a short run of the same code path (the case's quick mode);
- `--python <python>`: the interpreter with FluidCraft installed (default: the one running the launcher).

Before running, a launcher checks that the extension modules its solver path needs load, and stops with the CMake
option that builds a missing one. The runs set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, as the recorded runs did.
The bench modules read their settings from `FLUIDCRAFT_*` environment variables; the launchers set them.

## Heart: left heart at Re 4693

A left ventricle whose wall follows the 25 cine-MRI surfaces of a healthy volunteer over one cardiac cycle (0.81 s),
with the left atrium and its four pulmonary veins, the ascending aorta, and the open mitral leaflets as a funnel.
Re = UD/ν = 4693 with the mitral annulus diameter D = 42.634 mm, the peak E-wave velocity U = 0.3652 m/s and
ν = 3.3175e-6 m²/s (Newtonian, no turbulence model). The motion of the wall is prescribed. The valves are walls that
open and close with the volume curve; the open aortic valve is the whole annulus; the atrium and the aorta are rigid;
the ventricle wall moves along its normal. Eight cycles from rest on two grids, phase means over cycles 3 to 8.

**Data.** `python examples/showcases/heart/fetch_data.py --dest <folder>` downloads the data set "Reconstructed surfaces and
measured valve velocities" (figshare, doi:10.6084/m9.figshare.24615102, posted 2024, CC BY 4.0), the data of
Obermeier, Korte, Vellguth, Barbieri, Hellmeier, Berg and Goubergrits, GAMM-Mitteilungen (2023) e202370004,
doi:10.1002/gamm.202370004. It checks the zip's size and MD5 against figshare's record and the frame files against
the fingerprint of the recorded runs, and prints the folder to pass as `--data`. The solver reads the surfaces as
they are and, at every run: places them in a frame at the mitral annulus, smooths the frames in time (Fourier series
with a spline filter, then a volume-constrained shift along the normal), adds outlet pipes, and **raises the least
wall thickness between the left atrium and the aortic root from 1.61 mm in the data to 2.56 mm** (each surface moved
by at most 0.48 mm), so that the wall between the two lumens is closed on the grid.

**Grids, hardware and cost.**

| Grid | D/h | Stored cells | Steps per cycle | Time per step | GPU memory | GPU-hours |
|---|---|---|---|---|---|---|
| G1 | 50 (h = 0.853 mm) | 224 × 160 × 160 = 5.73 M | 3 600 | 0.18 s (28 804 steps in 5 166 s) | 22.7 GiB | 1.47 |
| G2 | 75 (h = 0.568 mm) | 336 × 256 × 256 = 22.0 M | 5 401 | 0.55 to 0.57 s | 85.9 to 87.9 GiB | 7.17 |

GPU memory is the peak sampled by `nvidia-smi` during the recorded runs. G2 needs an H200 (140 GiB). The first run
on a grid also builds the distance tables (G2: 1 019 s + 198 s) and caches them. Fluid cells (fluid fraction above
one half): G1 0.47 M to 0.63 M, G2 1.63 M to 2.17 M over the cycle.

**Headline numbers** (G1 against G2, phase means over cycles 3 to 8; the criterion is a relative difference of at
most 5 %):

| Quantity | G1 | G2 | Difference | Criterion |
|---|---|---|---|---|
| Mitral disk peak speed (m/s) | 0.633 | 0.590 | 7.2 % | missed |
| Aortic disk peak speed (m/s) | 1.186 | 1.200 | 1.2 % | met |
| Systolic VTI (cm) | 17.63 | 17.77 | 0.8 % | met |
| Diastolic VTI (cm) | 15.51 | 14.91 | 4.0 % | met |
| E/A | 2.01 | 1.95 | 3.4 % | met |
| Cycle-mean cavity kinetic energy (ρD³U²) | 0.373 | 0.344 | 8.4 % | missed |

Four of six are met; the two misses are in diastole (the mitral jet and the vortex it rolls up), where G2 is the
reference. Repeatability (cycles 3 to 5 against 6 to 8): 0.40 % on G1, 0.56 % on G2. Beside the data's 4D-flow MRI
(report only; one volunteer, one study): mitral disk peak 0.590 / 0.633 m/s (G2 / G1) against 0.554; aortic 1.200 /
1.186 against 1.354 (the open aortic valve spans the whole annulus); systolic VTI 17.77 / 17.63 cm against 22.96
(the study's FSI computation: 20.37); diastolic VTI 14.91 / 15.51 against 14.09 (14.98); E/A 1.95 / 2.01 against 1.67
(2.11). Run health on both grids: volume balance below 8e-17, wall flux within 4.4e-3 of the reference flow rate, no CG
solve at its iteration limit. On G2 the CG guard's acceptance gate was 1e-4 (100 times the tolerance 1e-6) from step
10 800 on; two solves ended above 1e-5 (1.07e-5 and 6.18e-5), none above 1e-4. The near-wall layer (about 0.6 mm) is
about one cell on G2.

**Run.**

```
python examples/showcases/heart/fetch_data.py --dest data/heart
python examples/showcases/heart/run.py --data <MRI folder> --out runs/heart              # G1, G2, then the table
python examples/showcases/heart/run.py --data <MRI folder> --out runs/heart --level G1   # G1 only (22.7 GiB)
python examples/showcases/heart/run.py --data <MRI folder> --out runs/heart-quick --quick
```

G2 runs in two segments as recorded: the first with the default acceptance gate, then (when the CG guard stops it) a
continuation from its last checkpoint with `--cg-accept 100`. `--geom` runs the geometry checks of the reference
layer first (`fluidcraft.cases.bodies.left_heart_3d geometry`). The table is `runs/heart/s2c/lv2_s2c.json` (and `lv2_s2c.png` when
matplotlib is installed).

## Chip cooling: water through silicon micropillars (H11)

Water cooling through staggered silicon micropillars etched into the back of a uniformly heated die, flow and heat
in fluid and silicon computed together. The structure is modelled on published descriptions of a silicon-integrated
micro-cooler (Lien et al., ECTC 2024 and 2025), with our own parameters: egg-shaped pillars 340 × 220 µm, 150 µm
tall; pillar pitches, the pillar outline, the 100 µm gap to the lid and the inlet and outlet are set by us. The box is
one streamwise strip of a cooling compartment, periodic across (two pitches, 800 µm); heat flux 2.3 W/mm² at the base,
silicon 130 W/m K, water at 40 °C, 3.6 L/min per die (sheet speed 3.38 m/s, Re = 1 128 on the pillar width). The
100 µm of silicon base inside the box is resolved; the remaining 525 µm is one-dimensional conduction (9.29 K). The
flow is unsteady: two flow-through times of spin-up, then time means over three. The temperature is advanced with the
velocity handed over every 32 steps; the silicon's heat capacity is scaled by 1e-3 to shorten its transient, and the
temperatures reported are time means.

**Grids, hardware and cost.**

| Run | h | Stored cells | Time per step | GPU-hours | Host memory |
|---|---|---|---|---|---|
| 12 rows, base grid | 6.25 µm | 1024 × 64 × 128 | 82 ms | 1.69 | 12.6 GiB |
| 24 rows (one compartment length), base grid | 6.25 µm | 2048 × 64 × 128 (16.8 M) | 153 ms | 6.34 | 20.0 GiB |
| 12 rows, refined grid | 3.125 µm | 2048 × 128 × 256 | 532 ms | 21.31 | 75.0 GiB |

GPU memory (peak sampled by `nvidia-smi` every 2 s during a short run of the same configuration on one H200, 120 s
of stepping after the set-up): 9.5 GiB on the base grid with 12 rows, 81.6 GiB on the refined grid with 12 rows.
Host memory is the batch scheduler's record of the recorded runs.

**Headline numbers.**

| Quantity | 12 rows, 6.25 µm | 12 rows, 3.125 µm | Base against refined | 24 rows, 6.25 µm |
|---|---|---|---|---|
| Time-mean pressure drop | 54.76 kPa | 51.15 kPa | +7.1 % (criterion 5 %: missed) | 106.06 kPa |
| Heated face, mean temperature rise | 13.47 K | 13.82 K | −2.5 % (met) | 15.33 K |
| Heated face, largest rise | 15.25 K | 15.32 K | −0.5 % (met) | 18.43 K |
| Junction estimate (largest rise + rest of base) | 24.5 K | 24.6 K | | 27.7 K |
| Pumping power per compartment | 0.365 W | 0.341 W | | 0.707 W |

Energy: the injected heat (8.456640 W for 12 rows) matches the exact value to 1.3e-14; the outlet's bulk temperature
rise is 3.0217 K against 3.0210 K from the energy balance (24 rows: 6.0456 against 6.0421 K). The pressure drop is
quoted from the refined grid (51.15 kPa for 12 rows); two grids give no observed order for it. The 24-row case was run
on the base grid only. The wall spacing is 4 to 5 wall units. Beside the published whole-chip figures (60 K to the
hottest junction and 5 W of pumping at 5.1 L/min; report only), this strip gives 27.7 K inside a compartment and
6.4 W for nine compartments at 3.6 L/min; the difference has not been traced.

**Run.**

```
python examples/showcases/chip/run.py --out runs/chip                                  # 12 rows, base grid (budget 9 000 s)
python examples/showcases/chip/run.py --out runs/chip --grid refined                   # 12 rows, 3.125 µm (budget 126 000 s)
python examples/showcases/chip/run.py --out runs/chip --rows 24                        # one compartment length
python examples/showcases/chip/run.py --out runs/chip-quick --quick                    # 300 s
```

A run that reaches its time budget leaves a checkpoint and resumes when the same command is given again. After each
run `examples/showcases/chip/table.py` writes `runs/chip/h11_table.json` from every report in the folder, with the grid comparison
once both 12-row grids are there.

## Fish: one 3D eel

The 3D eel of Kern and Koumoutsakos (2006) in two gaits, the Carling gait and the Kern fast gait, swimming freely from rest in four degrees of
freedom, Re = L²/(νT) = 7143, on three grids. The box is 4L × 2L × 1L; a window follows the swimmer in x and
y with damping zones on the open sides; z is periodic at 1L (1L against 2L lowers the speed by about 0.4 %, one
measurement at L/h 64). QUICK convection; 16 periods; the speed is the mean over [14T, 16T].

**Grids, hardware and cost.** L/h 64 (40 ms per step), 128 (137 ms), 256 (1024 × 512 × 256 = 134 M cells, 0.64 to
0.68 s per step, 32.4 (Carling gait) and 32.3 (Kern fast gait) CG iterations per step in the last segment, 16 384 steps). GPU-hours:
L/h 64 and 128 together 0.84; L/h 256 for both gaits 7.79 (3.84 for the Carling gait and 3.95 for the Kern fast gait, about 4 h per gait,
including the frame output). GPU memory on the L/h 256 grid: 32.9 GiB (35.3 × 10⁹
bytes, measured on the same grid with the earlier moving-body step). On L/h 64 and 128 the core's `Swim` and that step
agree to 3e-11 to 4e-9 in the mean speed.

**Headline numbers** (forward speed in body lengths per period):

| Gait | L/h 64 | L/h 128 | L/h 256 | Observed order | Extrapolated | GCI (fine grid) | L/h 256 against the literature |
|---|---|---|---|---|---|---|---|
| Carling gait | 0.301473 | 0.359888 | 0.382589 | 1.36 | 0.3970 | 4.7 % | Kern 2006 (0.40) −4.4 %, Dorschner 2017 (0.415) −7.8 %; band [0.38, 0.435] |
| Kern fast gait | 0.364217 | 0.427493 | 0.452953 | 1.31 | 0.4701 | 4.7 % | Kern 2006 (0.47) −3.6 %, Bhalla 2014 (0.455, read from a figure) −0.4 %, Bergmann & Iollo 2016 (0.51) −11.2 %; band [0.45, 0.535] |

Both L/h 256 speeds lie 0.003 L/T above the lower edge of their literature bands. The Carling gait is still rising at 16T on
L/h 256 (by 1.4e-4 and 8e-5 per period over the last two periods); the Kern fast gait is level to 1e-4. The observed order comes
from three grids. The body comes within 0.8 % of the window's reach (largest extent 0.5656 against 0.5703).

**Run.**

```
python examples/showcases/fish/run_eel.py --out runs/eel                               # L/h 64 and 128, both gaits
python examples/showcases/fish/run_eel.py --out runs/eel --set 256 --gait carling      # about 4 h
python examples/showcases/fish/run_eel.py --out runs/eel --set 256 --gait kern_fast
python examples/showcases/fish/run_eel.py --out runs/eel-quick --quick                  # L/h 32, 0.25 period
```

With `--budget <s>` a run stops at its next checkpoint after that many seconds and resumes when the same command is
given again (the recorded L/h 256 runs ran as three segments of 5 100 s). After each run `examples/showcases/fish/table_eel.py`
writes `runs/eel/summary.json` (order, extrapolation, GCI, literature) from every report in the folder. The L/h 256
runs write frames of the last two periods; `python examples/showcases/fish/render_swim.py runs/eel/lh256-carling` turns them into stills
and films (matplotlib, ffmpeg).

## Fish: two eels in line

Two eels with the Kern fast gait in line, centres 1.5 L apart at the start, each free in four degrees of freedom, Re = 7143, 20 periods,
on the 3D core's swimmers (recorded on the earlier moving-body step; the core gives the same per-period speeds to
6e-10 over the first periods). The box is 6L × 4L × 1L; the window follows the leader with damping
zones in x (1.5 L ahead) and in y (2 L either side of the leader); z is periodic at 1L. Runs: the pair in phase and
with the follower half a period behind at L/h 128, the pair in phase at L/h 64, and the single fish in the same window
on both grids.

**Grids, hardware and cost.** L/h 128: about 50 M cells, 910 ms per step for the pair, 230 ms for the single fish;
L/h 64: 159 ms per step for the pair. GPU-hours: pair in phase 2.89, follower behind 2.63, single fish 0.68 (all
L/h 128), L/h 64 set 0.52; 6.72 together.

GPU memory of the pair at L/h 128: 31.7 GiB (peak sampled by `nvidia-smi` every 2 s during a short run of the same
configuration on one H200, 26 steps to t = 0.05 T).

**Headline numbers.** While the follower swims in the leader's wake (the last two whole periods before its lateral
offset first exceeds 0.1 L), against the single fish in the same window and time:

| Run | L/h | Window | Leader speed | Follower speed | Follower cost of transport |
|---|---|---|---|---|---|
| In phase | 128 | [9T, 11T] | +0.18 % | +2.2 % | −2.8 % |
| Follower 0.5 T behind | 128 | [11T, 13T] | +0.11 % | +1.9 % | −2.0 % |
| In phase | 64 | [11T, 13T] | +0.27 % | +4.0 % | −5.1 % |

Single fish in this window: 0.427316 (L/h 128) and 0.364143 (L/h 64) L/T over [18T, 20T]. Without control the
follower drifts out of the wake at 12T to 14T and is then slower than the single fish (−3.1 %, −3.6 %, −3.4 % over
[18T, 20T]); no steady tandem forms. The in-wake gain comes from two grids and halves from L/h 64 to 128; it is not
extrapolated. The power in the in-wake window is the mean of 16 stored samples per period, so the speed is the primary
number and the cost of transport indicative. The comparison with the literature is by direction: the drift out of the
wake agrees with Verma, Novati and Koumoutsakos (PNAS 2018).

**Run.**

```
python examples/showcases/fish/run_tandem.py --out runs/tandem                         # the four runs, then the table
python examples/showcases/fish/run_tandem.py --out runs/tandem --run set64             # one of inphase128, behind128, set64, single128
python examples/showcases/fish/run_tandem.py --out runs/tandem-quick --quick            # L/h 16, one period
```

`examples/showcases/fish/table_tandem.py` writes `runs/tandem/school_table.json` and, with matplotlib, `school.png`. Frames go to
`runs/tandem/<run>/fields` (`python examples/showcases/fish/render_swim.py runs/tandem/inphase128/fields --fps 8`).
