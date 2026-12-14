# Chip cooling: water through silicon micropillars

Water cooling through staggered silicon micropillars etched into the back of a uniformly heated die, with flow and
heat in water and silicon computed together (conjugate heat transfer).

## Set-up

The structure is modelled on published descriptions of a silicon-integrated micro-cooler by TSMC (Lien et al., IEEE
ECTC 2024 and 2025), with our own parameters. The egg-shaped pillars are 340 × 220 µm and 150 µm tall; the pillar
pitches (read from the Fourier peaks of a photograph), the pillar outline, the 100 µm gap between the
pillar tips and the lid, and the inlet and outlet are set by us.

- The box is one streamwise strip of a cooling compartment, periodic across (two pitches, 800 µm).
- Uniform heat flux of 2.3 W/mm² at the base; silicon with a conductivity of 130 W/m K; water at 40 °C; 3.6 L/min per
  die, which gives a sheet speed of 3.38 m/s and Re = 1 128 on the pillar width.
- The 100 µm of silicon base inside the box is resolved; the remaining 525 µm of the base is added as
  one-dimensional conduction (9.29 K).
- The flow is unsteady: two flow-through times of spin-up, then time means over three. The temperature is advanced
  with the velocity handed over every 32 steps. The silicon's heat capacity is scaled by 1e-3 to shorten its
  transient, so the solid temperatures reported are time means.

## Solver path

The 3D CUDA core: flow on `fluidcraft.cuda.step3d` (QUICK convection, BDIM at the pillar walls) and conjugate heat
on `fluidcraft.cuda.heat3d`, both in extension module `_fluidcraft_step3d`.

## Grids and cost (one H200 per run)

| Run | h | Stored cells | Time per step | GPU-hours | GPU memory | Host memory |
| --- | --- | --- | --- | --- | --- | --- |
| 12 rows, base grid | 6.25 µm | 1024 × 64 × 128 | 82 ms | 1.69 | 9.5 GiB | 12.6 GiB |
| 24 rows (one compartment length), base grid | 6.25 µm | 2048 × 64 × 128 (16.8 M) | 153 ms | 6.34 | | 20.0 GiB |
| 12 rows, refined grid | 3.125 µm | 2048 × 128 × 256 (5.86e7 interior cells) | 532 ms | 21.31 | 81.6 GiB | 75.0 GiB |

The temperature step costs about twice the flow step. GPU memory is the peak sampled by `nvidia-smi` every 2 s
during a short run of the same configuration on one H200 (120 s of stepping after the set-up); host memory is the
scheduler's record of the recorded runs. The near-wall spacing is about 4 to 5 wall units.

## Results

| Quantity | 12 rows, 6.25 µm | 12 rows, 3.125 µm | Base against refined | 24 rows, 6.25 µm |
| --- | --- | --- | --- | --- |
| Time-mean pressure drop | 54.76 kPa | 51.15 kPa | +7.1% (criterion 5%: missed) | 106.06 kPa |
| Heated face, mean temperature rise | 13.47 K | 13.82 K | -2.5% (met) | 15.33 K |
| Heated face, largest rise | 15.25 K | 15.32 K | -0.5% (met) | 18.43 K |
| Junction estimate (largest rise + rest of the base) | 24.5 K | 24.6 K | | 27.7 K |
| Pumping power per compartment | 0.365 W | 0.341 W | | 0.707 W |

The pressure drop is quoted from the refined grid: 51.15 kPa over 12 rows. It differs by 7.1% between the two grids,
which misses the 5% criterion; with two grids no observed order can be given, and the cause of the difference has not
been examined (the cell-sized thickness of the immersed wall is the first suspect, not verified). The temperatures
agree to 2.5% (mean) and 0.5% (largest rise).

The 24-row case was run on the base grid only. By the 12-row comparison its pressure drop and pumping power
(106 kPa; 0.707 W per compartment, 6.4 W for nine compartments) are estimated to be about 7% high and its mean
temperature rise 2% to 3% low.

Energy: the heat injected into the base equals the prescribed 8.45664 W (12 rows) to a relative 1.3e-14 on the base
grid and 6.6e-15 on the refined grid. The outlet's bulk temperature rise is 3.0217 K against 3.0210 K from the energy
balance on the base grid (0.024%) and 3.0243 K on the refined grid (0.11%); with 24 rows 6.0456 K against 6.0421 K.

Beside the published whole-chip figures (60 K to the hottest junction and 5 W of pumping at 5.1 L/min; reported, not
compared), this strip gives 27.7 K inside a compartment (junction estimate) and 6.4 W for nine compartments at
3.6 L/min, both from the 24-row run on the base grid only, where pressure drop and power are estimated to be about 7%
high; the difference has not been traced.

## Run

Install the package and build the CUDA layer first ([docs/install.md](../install.md)).

```
python examples/showcases/chip/run.py --out runs/chip                                  # 12 rows, base grid (budget 9 000 s)
python examples/showcases/chip/run.py --out runs/chip --grid refined                   # 12 rows, 3.125 µm (budget 126 000 s)
python examples/showcases/chip/run.py --out runs/chip --rows 24                        # one compartment length
python examples/showcases/chip/run.py --out runs/chip-quick --quick                    # 300 s
```

A run that reaches its time budget leaves a checkpoint and resumes when the same command is given again. After each
run `examples/showcases/chip/table.py` writes `runs/chip/h11_table.json` from every report in the folder, with the grid comparison
once both 12-row grids are there. `fluidcraft certify chip_micropillars_3d.run --report <report>` checks the injected heat against the
exact input and the outlet temperature rise against the energy balance. [examples/showcases/README.md](../../examples/showcases/README.md)
lists the launcher options.
