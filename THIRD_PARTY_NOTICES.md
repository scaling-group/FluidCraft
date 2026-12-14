# Third-party notices

FluidCraft is licensed under the [Apache License 2.0](LICENSE). This repository vendors no third-party source
code. Third-party software it uses is installed as a dependency and keeps its own licence; third-party reference
data shipped for the validation cases keeps its attribution below.

## Software dependencies (not vendored)

| Component | Use | Licence |
| --- | --- | --- |
| [JAX](https://github.com/jax-ml/jax) | reference layer, array runtime | Apache-2.0 |
| [NumPy](https://numpy.org) | arrays, input and output | BSD-3-Clause |
| [SciPy](https://scipy.org) | some validation cases; case discovery imports it | BSD-3-Clause |
| [nanobind](https://github.com/wjakob/nanobind) | Python bindings of the CUDA layer (build time) | BSD-3-Clause |
| [CMake](https://cmake.org), [Ninja](https://ninja-build.org) | build of the CUDA layer | BSD-3-Clause, Apache-2.0 |
| NVIDIA CUDA Toolkit | compiler and runtime of the CUDA layer | NVIDIA CUDA Toolkit EULA |
| [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) 1.11.0 | comparison scripts in `tests/comparisons/waterlily` only, installed by Julia's package manager from `Project.toml` and `Manifest.toml` | MIT |

## Reference data (`src/fluidcraft/cases/data`)

Each file is described in `src/fluidcraft/cases/data/README.md`.

- `tgv_re1600_spectral512.dat`: pseudo-spectral solution of the 3D Taylor-Green vortex at Re = 1600 on 512³
  (case C3.5) distributed by the 1st International Workshop on High-Order CFD Methods (2012); line endings changed
  to LF, otherwise unchanged.
- `ramsak2015_conjugate_step.json`: values printed in the tables of Ramšak (2015), Int. J. Heat Mass Transfer 84,
  791-799.
- `v4_detullio2009_digitised.json`: curves read from figures of de Tullio, Cristallo, Balaras & Verzicco (2009),
  J. Fluid Mech. 622, 259-290.
- `v3_digitised.json`: curves read from figures of Stijnen, de Hart, Bovendeerd & van de Vosse (2004), J. Fluids
  Struct. 19, 835-850.

Digitised values are readings of the published figures with their reading errors, not numbers printed by the
sources.

## Reference data in the comparisons (`tests/comparisons`)

- `tests/comparisons/openfoam/step_cht/ramsak2015_tables.json`: values printed in the tables of Ramšak (2015), Int. J. Heat
  Mass Transfer 84, 791-799 (the same file as `src/fluidcraft/cases/data/ramsak2015_conjugate_step.json`).

## External data fetched at run time (not distributed)

- Heart showcase: the data set "Reconstructed surfaces and measured valve velocities" (figshare,
  doi:10.6084/m9.figshare.24615102, file `Reconstructions&Velocities.zip`), licensed CC BY 4.0, which belongs to
  Obermeier, Korte, Vellguth, Barbieri, Hellmeier, Berg and Goubergrits, GAMM-Mitteilungen (2023) e202370004,
  doi:10.1002/gamm.202370004. The showcase's fetch script downloads it; results and films derived from it carry
  this attribution and state the geometry changes listed in `docs/showcases/heart.md`.
