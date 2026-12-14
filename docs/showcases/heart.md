# Heart: left heart at Re 4693

A left ventricle whose wall follows the cine-MRI surfaces of a healthy volunteer over one cardiac cycle (0.81 s),
with the left atrium and its four pulmonary veins, the ascending aorta, and the open mitral leaflets as a funnel.
The motion of the wall is prescribed; the flow it drives is computed.

## Set-up

- Reynolds number Re = UD/ν = 4693, with the mitral annulus diameter D = 42.634 mm, the peak E-wave velocity
  U = 0.3652 m/s and ν = 3.3175e-6 m²/s. Blood is Newtonian.
- The valves are walls that open and close with the volume curve; the open aortic valve is the whole annulus; the
  mitral valve is a rigid funnel; the atrium and the aorta are rigid; the ventricle wall moves along its normal.
- Eight cycles from rest on two grids; the results are phase means over cycles 3 to 8.

## Data and the changes made to it

The geometry and its motion come from the data set "Reconstructed surfaces and measured valve velocities"
(figshare, doi:10.6084/m9.figshare.24615102, file `Reconstructions&Velocities.zip`), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which belongs to Obermeier, Korte, Vellguth, Barbieri,
Hellmeier, Berg and Goubergrits, GAMM-Mitteilungen (2023) e202370004, doi:10.1002/gamm.202370004. It is not
distributed with FluidCraft: `examples/showcases/heart/fetch_data.py` downloads it and checks the zip's size and MD5 against
the figshare record and the frame files against the fingerprint of the recorded runs.

The solver reads the surfaces as they are and, at every run, changes them as follows: it places them in a frame at
the mitral annulus; smooths the 25 frames in time (a Fourier series with a spline filter, then a volume-constrained
shift along the normal); adds outlet pipes; and raises the least wall thickness between the left atrium and the
aortic root from 1.61 mm in the data to 2.56 mm (each surface moves by at most 0.48 mm), so that the wall between
the two lumens is closed on the grid. Results and films derived from the data carry this attribution and these
changes.

## Solver path

The 3D CUDA core with a deforming body (`fluidcraft.cuda.deform3d`, extension module `_fluidcraft_step3d`), QUICK
convection, BDIM at the moving wall, which spreads the wall over about one cell.

## Grids and cost (one H200 per run)

| Grid | D/h | Stored cells | Steps per cycle | Time per step | Per cycle | GPU memory | GPU-hours (8 cycles) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | 50 (h = 0.853 mm) | 224 × 160 × 160 = 5.73 M | 3 600 | 0.18 s (28 804 steps in 5 166 s) | about 11 min | 22.7 GiB | 1.47 |
| G2 | 75 (h = 0.568 mm) | 336 × 256 × 256 = 22.0 M | 5 401 | 0.55 to 0.57 s | about 51 min | 86 to 88 GiB | 7.17 |

The cell counts are the whole box; the cells more than half filled with blood number 0.47 M to 0.63 M on G1 and
1.63 M to 2.17 M on G2 over the cycle. GPU memory is the peak sampled by `nvidia-smi` during the recorded runs, so G2
needs a GPU with more than 80 GB. The first run on a grid also builds the distance tables (G2: 1 019 s + 198 s) and
caches them. The near-wall layer is about 0.6 mm thick, so it spans about one cell on both grids; at the aortic
valve at peak ejection the Reynolds number is about 1e4.

## Results

G1 against G2, phase means over cycles 3 to 8; the criterion is a relative difference of at most 5%.

| Quantity | G1 | G2 | Difference | Criterion |
| --- | --- | --- | --- | --- |
| Mitral disk peak speed (m/s) | 0.633 | 0.590 | 7.2% | missed |
| Aortic disk peak speed (m/s) | 1.186 | 1.200 | 1.2% | met |
| Systolic VTI (cm) | 17.63 | 17.77 | 0.8% | met |
| Diastolic VTI (cm) | 15.51 | 14.91 | 4.0% | met |
| E/A | 2.01 | 1.95 | 3.4% | met |
| Cycle-mean cavity kinetic energy (ρD³U²) | 0.373 | 0.344 | 8.4% | missed |

Four of six are met. The two misses are in diastole (the mitral jet and the vortex it rolls up); G2 is the reference,
and no third grid was run.

Run health on both grids: the moving wall's volume balance holds to round-off (largest relative excess 6.9e-17 on G1
and 7.5e-17 on G2); the discrete wall flux follows dV/dt to within 4.35e-3 (G1) and 4.19e-3 (G2) of the reference
flow rate, against a bound of 5e-3; the pressure solves took a median of 7 iterations and at most 15 (G1) and 110
(G2), none at the iteration limit. On G2 one pressure solve stagnated at a relative residual of 1.07e-5 against the
acceptance gate of 1e-5, so this criterion as first written is missed; the run was continued from its checkpoint at
step 10 800 with the gate widened to 1e-4, and 13 solves were accepted under the wider gate, two of them above 1e-5
and the worst at 6.18e-5. The residual levels off at weakly connected wall cells, which sets this floor.
Cycle-to-cycle repeatability of the phase-averaged cavity kinetic energy (cycles 3 to 5 against 6 to 8) is 0.40% on
G1 and 0.56% on G2 (bound 5%).

Beside the 4D-flow MRI of the same volunteer in the data set (reported, not judged: one volunteer, one study), with
the study's own FSI computation in brackets where it gives the value:

| Quantity | G2 | G1 | 4D-flow MRI |
| --- | --- | --- | --- |
| Mitral disk peak speed (m/s) | 0.590 | 0.633 | 0.554 |
| Aortic disk peak speed (m/s) | 1.200 | 1.186 | 1.354 |
| Systolic VTI (cm) | 17.77 | 17.63 | 22.96 (FSI 20.37) |
| Diastolic VTI (cm) | 14.91 | 15.51 | 14.09 (FSI 14.98) |
| E/A | 1.95 | 2.01 | 1.67 (FSI 2.11) |

In the model the open aortic valve spans the whole annulus; with it the aortic disk peak is 11.4% (G2) and 12.4% (G1)
below the MRI value, and the systolic VTI 22.6% (G2) and 23.2% (G1) below.

## Run

Install the package and build the CUDA layer first ([docs/install.md](../install.md)).

```
python examples/showcases/heart/fetch_data.py --dest data/heart
python examples/showcases/heart/run.py --data <MRI folder> --out runs/heart              # G1, G2, then the table
python examples/showcases/heart/run.py --data <MRI folder> --out runs/heart --level G1   # G1 only (22.7 GiB)
python examples/showcases/heart/run.py --data <MRI folder> --out runs/heart-quick --quick
```

`fetch_data.py` prints the folder to pass as `--data`. G2 runs in two segments as recorded: the first with the
default acceptance gate, then, when the pressure-solver guard stops it, a continuation from its last checkpoint with
`--cg-accept 100`. `--geom` runs the geometry checks of the reference layer first. The table script
`examples/showcases/heart/table.py` writes `runs/heart/s2c/lv2_s2c.json` (and `lv2_s2c.png` when matplotlib is installed).
[examples/showcases/README.md](../../examples/showcases/README.md) lists the launcher options.
