# Contributing to FluidCraft

Contributions are welcome: new validation cases, fixes, operators, documentation. This page says how to set up, how
to test, and what a pull request needs before it can be reviewed. Contributions are accepted under the Apache
License 2.0 ([LICENSE](LICENSE), section 5).

## Set-up

```
git clone https://github.com/scaling-group/FluidCraft
cd FluidCraft
uv venv && . .venv/bin/activate
uv pip install -e ".[dev]"
python -c "import fluidcraft; fluidcraft.status()"
```

`fluidcraft.status()` reports which parts load: the reference layer, the eight CUDA extension modules, the GPU and
the JAX backend.

## Tests on a CPU

```
pytest tests/suite                                                                     # the suite; CUDA tests are skipped with their reason
pytest tests/suite/test_status.py tests/suite/test_showcases.py tests/suite/test_cli.py tests/suite/test_harness.py   # seconds
fluidcraft certify taylor-green-abc --quick                                       # order of accuracy against the exact solution
```

The test suite turns on float64 for JAX (`tests/suite/conftest.py`); the reference layer is verified in double
precision. Tests that need a CUDA extension module are skipped when it is not built, with the reason in the report.

## The CUDA layer

The CUDA layer is built for sm_90 and tested on H200. Build it as described in [docs/install.md](docs/install.md)
(`uv pip install "jax[cuda12]==0.12.0.1"`, `uv pip install -e ".[cuda,dev]"`, then `cuda/install.sh`), then check it:

```
python -m tests.checks.periodic_step3d D2 --quick     # three 32^3 cases, CUDA layer against the reference layer
pytest tests/suite                                 # the full suite; 2.57 hours on one H200 with all eight modules
```

A change to a device path must leave the full suite passing on an H200 with the same pass and skip counts as before,
apart from the tests it adds.

## Rules for changes to the solver

1. **Write the criteria first.** Before a run that is meant to show something, write down what is measured, on which
   cases and grids, and the threshold. Commit them with the change.
2. **Reference layer first.** A new operator or kernel is written first in the JAX reference layer
   (`src/fluidcraft/ref`), as a named option whose default is the old behaviour, and its order of accuracy is measured
   on exact or manufactured solutions over at least three grids. Only then is it written in the CUDA layer (`cuda/`,
   Python entry points in `src/fluidcraft/cuda`).
3. **Lockstep against the reference layer.** A device path is compared with the reference layer step by step on the
   same grid, in fp64, with the pressure solver at its verification tolerance (1e-10): a change of arithmetic agrees
   to a relative difference of about 1e-12 to 1e-10; a change of data movement only (layouts, buffers, launch order)
   is bitwise identical to the path before the change; two runs of the same path are bitwise identical. No atomics,
   no fast-math.
4. **Existing results stay.** With a new option switched off, every existing case gives the same numbers as before
   (bitwise on the device paths).
5. **Certify.** Run `fluidcraft certify <case> --quick` for every case the change touches (on an H200 for device
   paths) and `fluidcraft certify <case> --report <report.json>` on full runs, and paste the certificates into the
   pull request.
6. **Never change an expected value, a threshold or a reference number to make a test pass.** If a result moves,
   find out why; if the new value is right, say so in the pull request with the evidence.
7. **Numbers with their scope and misses.** A number in a document or a pull request comes with its grid, hardware,
   solver path and settings, and with the criteria it missed. Speed is stated for unsteady flows and moving
   boundaries, with the hardware and settings of both sides and the median of three launches.

The three agent skills in [skills/](skills) spell these steps out for changes of a case, of the composition and of
a core operator; they are a useful checklist for people too.

## A new validation case

A case module in one of the physics subpackages of `src/fluidcraft/cases` (`flows`, `heat`, `bodies`,
`structures`) exposes a mapping `CASES` from case names to run functions; a run function
takes `quick` (coarse and short, used by `--quick`) and returns a JSON-ready report with its own `checks`. Add a test
in `tests/suite/`. It enters the catalogue
(`src/fluidcraft/harness/catalogue.json`) with a result on record: the quantity, the reference value and its sources
cited by paper, our value, the error, the grids, the scheme and wall treatment, the cost, and the misses. It is
judged ("validated") only against at least two independent sources; otherwise it is reported ("report-only").

## Pull requests

- One topic per pull request, with a short description of what changed and why.
- The tests you ran and their result (CPU, and H200 for device paths), the certificates, and for a numerical change
  the measured order or the comparison with the reference layer.
- Documents updated where the change touches them ([docs/validation.md](docs/validation.md), the
  catalogue).
