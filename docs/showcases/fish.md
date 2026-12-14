# Fish: self-propelled 3D eels

The 3D eel of Kern and Koumoutsakos (2006), swimming freely from rest: its body deforms with a prescribed gait, and
its motion in four degrees of freedom follows from the fluid's load through the implicit body coupling. Two sets of
runs: one eel on three grids, and two eels in line.

## One eel

### Set-up

- Two gaits, the Carling gait (the reference gait, arcsin midline) and the Kern fast gait; Re = L²/(νT) = 7143.
- The box is 4L × 2L × 1L. A window follows the swimmer in x and y, with damping zones on the open sides; z is
  periodic at 1L. In an 8L × 4L box at L/h 64 on the earlier moving-body step, a z period of 2L instead of 1L raised
  the speed by 0.46% (Carling gait) and 0.38% (Kern fast gait).
- QUICK convection; 16 periods from rest; the speed is the mean over [14T, 16T]; time step 1/1024 T at L/h 256.

### Solver path

The 3D CUDA core with the self-propelled swimmer (`fluidcraft.cuda.swim3d`, extension module `_fluidcraft_step3d`).
On L/h 64 and 128 it reproduces the mean speeds of the earlier moving-body step to 3e-11 to 4e-9
(relative).

### Grids and cost (one H200 per run)

| L/h | Stored cells | Time per step | GPU-hours |
| --- | --- | --- | --- |
| 64 | 256 × 128 × 64 | 40 ms | 0.84 for L/h 64 and 128, both gaits |
| 128 | 512 × 256 × 128 | 137 ms | |
| 256 | 1024 × 512 × 256 = 1.34e8 | 0.64 to 0.68 s (16 384 steps; 32.4 (Carling gait) and 32.3 (Kern fast gait) conjugate-gradient iterations per step in the last segment) | 7.79 for both gaits: 3.84 (Carling gait) and 3.95 (Kern fast gait), about 4 h per gait, including frame output |

GPU memory on the L/h 256 grid: 32.9 GiB (35.3 × 10⁹ bytes), measured on the same grid with the earlier moving-body step.

### Results

Forward speed in body lengths per period:

| Gait | L/h 64 | L/h 128 | L/h 256 | Observed order | Extrapolated | GCI (fine grid) | L/h 256 against the literature |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Carling gait | 0.301473 | 0.359888 | 0.382589 | 1.36 | 0.3970 | 4.7% | Kern 2006 (0.40) -4.4%, Dorschner 2017 (0.415) -7.8%; range [0.38, 0.435] |
| Kern fast gait | 0.364217 | 0.427493 | 0.452953 | 1.31 | 0.4701 | 4.7% | Kern 2006 (0.47) -3.6%, Bhalla 2014 (0.455, read from a figure) -0.4%, Bergmann & Iollo 2016 (0.51) -11.2%; range [0.45, 0.535] |

Both L/h 256 speeds lie inside the published ranges, 0.003 above their lower edges. Swimming speeds are reported,
not judged: no single published value is taken as the reference. The observed order comes from three grids only.
The Carling gait is still rising at 16T on L/h 256 (by 1.4e-4 and 8e-5 per period over the last two periods); the Kern fast gait is level to
1e-4. The body comes within 0.8% of the window's reach (largest extent 0.5656 L against 0.5703 L).

## Two eels in line

### Set-up

- Two eels with the Kern fast gait in line, centres 1.5 L apart at the start, each free in four degrees of freedom, Re = 7143,
  20 periods.
- The box is 6L × 4L × 1L. The window follows the leader, with damping zones in x (1.5 L ahead of the leader) and in
  y (2 L to either side of it); z is periodic at 1L.
- Runs: the pair in phase and with the follower half a period behind at L/h 128, the pair in phase at L/h 64, and the
  single fish in the same window on both grids.

### Solver path

The 3D CUDA core with the self-propelled swimmers (`fluidcraft.cuda.swim3d`, extension module `_fluidcraft_step3d`),
the window following the leader (`fringe_body=0`), the work of each body recorded (`power`). The runs were recorded on
the earlier moving-body step; their first periods on the core give the same per-period speeds to 2e-10 to 6e-10 and
the same centres to 2e-11 (relative; L/h 64 over 2 periods, L/h 128 over 1 period), at 881 ms (L/h 128) and 161 ms
(L/h 64) per step for the pair.

### Grids and cost (one H200 per run)

| Run | Cells | Time per step | GPU-hours |
| --- | --- | --- | --- |
| Pair in phase, L/h 128 | 768 × 512 × 128 = 5.0e7 | 910 ms | 2.89 |
| Follower half a period behind, L/h 128 | 5.0e7 | | 2.63 |
| Single fish, L/h 128 | 5.0e7 | 230 ms | 0.68 |
| L/h 64 set (pair in phase and single fish) | 384 × 256 × 64 | 159 ms for the pair | 0.52 |

GPU memory of the pair at L/h 128: 31.7 GiB, measured with the earlier moving-body step (peak sampled by `nvidia-smi`
every 2 s during a short run of the same configuration on one H200, 26 steps to t = 0.05 T).

### Results

While the follower swims in the leader's wake (the last two whole periods before its lateral offset first exceeds
0.1 L), against the single fish in the same window and time:

| Run | L/h | Window | Leader speed | Follower speed | Follower cost of transport |
| --- | --- | --- | --- | --- | --- |
| In phase | 128 | [9T, 11T] | +0.18% | +2.2% | -2.8% |
| Follower 0.5 T behind | 128 | [11T, 13T] | +0.11% | +1.9% | -2.0% |
| In phase | 64 | [11T, 13T] | +0.27% | +4.0% | -5.1% |

The single fish swims at 0.427316 (L/h 128) and 0.364143 (L/h 64) L/T over [18T, 20T]. Without control the follower
leaves the wake (its lateral offset passes 0.1 L at 11.75T, 13.6T and 13.9T in the three runs) and is then slower
than the single fish by 3.1%, 3.6% and 3.4% over [18T, 20T]; no steady tandem forms. The in-wake gain comes from two
grids and halves from L/h 64 to 128; it is not extrapolated, and the state after the drift is not grid-converged.
The power in the in-wake window is the mean of 16 stored samples per period, so the speed is the primary number and
the cost of transport is indicative. The comparison with the literature is by direction: the drift out of the wake
agrees with Verma, Novati and Koumoutsakos (PNAS 2018).

Run health: all four runs reach 20T with finite fields, the pressure solve takes at most 6 iterations, and the bodies
do not touch; the follower's largest lateral offset is 0.88 L.

## Run

Install the package and build the CUDA layer first ([docs/install.md](../install.md)).

```
python examples/showcases/fish/run_eel.py --out runs/eel                               # L/h 64 and 128, both gaits
python examples/showcases/fish/run_eel.py --out runs/eel --set 256 --gait carling      # about 4 h
python examples/showcases/fish/run_eel.py --out runs/eel --set 256 --gait kern_fast
python examples/showcases/fish/run_eel.py --out runs/eel-quick --quick                  # L/h 32, 0.25 period

python examples/showcases/fish/run_tandem.py --out runs/tandem                         # the four runs, then the table
python examples/showcases/fish/run_tandem.py --out runs/tandem --run set64             # one of inphase128, behind128, set64, single128
python examples/showcases/fish/run_tandem.py --out runs/tandem-quick --quick            # L/h 16, one period
```

With `--budget <s>` an eel run stops at its next checkpoint after that many seconds and resumes when the same command
is given again (the recorded L/h 256 runs ran as three segments of 5 100 s). `examples/showcases/fish/table_eel.py` writes
`runs/eel/summary.json` (order, extrapolation, GCI, literature) and `examples/showcases/fish/table_tandem.py` writes
`runs/tandem/school_table.json` (and `school.png` with matplotlib). The L/h 256 runs write frames of the last two
periods; `python examples/showcases/fish/render_swim.py runs/eel/lh256-carling` turns them into stills and films (matplotlib, ffmpeg), and
`python examples/showcases/fish/render_swim.py runs/tandem/inphase128/fields --fps 8` does the same for the tandem.
[examples/showcases/README.md](../../examples/showcases/README.md) lists the launcher options.
