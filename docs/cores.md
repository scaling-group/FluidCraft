# Solver cores

FluidCraft solves a flow problem through a **core**. A core takes a case description and a resolution and
returns the histories of the observables and the final fields.

| Core | Method | Where it runs |
|---|---|---|
| `projection` (default) | incompressible Navier-Stokes, projection method on a staggered (MAC) grid, bodies immersed by BDIM; JAX reference layer and CUDA layer | every case of the catalogue |

The momentum step treats viscosity explicitly, with a time step of at most h^2 / (2 d nu) in d dimensions (the limit
the cost model of `fluidcraft advise` uses, `src/fluidcraft/harness/cost.py`), so a low Reynolds number on a fine
grid takes many steps. The 3D CUDA core runs on grids whose stored sizes along axes 1 and 2
are multiples of 32 and whose box sizes halve evenly down the multigrid levels (`cuda/poisson3d/src/solver.cu`).

## The case description

`fluidcraft.core.CaseDescription` states a problem in physical units, with no discretisation in it:

- the domain, a box from the origin, and the kind of each side: `periodic`, `wall` (no slip, at rest), `inflow`
  (a velocity profile) or `outflow`;
- the fluid: kinematic viscosity `nu` and density `rho`;
- the bodies, each by its signed distance function (negative inside);
- the start (`initial`), the end time, and the exact solution when there is one;
- the observables: the force on every body, pressure probes (a probe with a normal is a wall point) and pressure
  differences between probes;
- the reference velocity, length and area: Re = u_ref l_ref / nu, force coefficients 2 F / (rho u_ref^2 A),
  and the resolution is counted in cells per reference length.

A core answers `supports(case)` with `None` or the reason it cannot run the case, and `run(case, resolution)`
with a `CoreResult`: one time axis, the forces (per unit depth in 2D), the pressure histories, the final velocity
and pressure with the points where they live, and the core's metadata (spacing, time step, steps, wall clock,
and what the core needs to state, such as the Mach number of a weakly compressible core).

## Switching the core

Command line: `--core <name>` goes before the command; `fluidcraft --help` lists the registered cores.

```
fluidcraft --core <name> list                         # the cases this core runs
fluidcraft --core <name> info schaefer-turek-2d       # the entry as seen through the core
fluidcraft --core <name> certify schaefer-turek-2d --quick
```

A catalogue id, a bench case or a bare name all work; an entry without a block for the core is refused with the
cores it has. Without `--core` every catalogue case runs on the projection core.

Python:

```python
import jax
jax.config.update("jax_enable_x64", True)
from fluidcraft import core
from fluidcraft.cases.common import descriptions

case = descriptions.schaefer_turek_2d("2D-1")
print(core.supporting(case))                          # {core name: None or the reason it does not run case}
result = core.get("projection").run(case, None, t_end=0.3)
coef = result.coefficients(case)["cylinder"]          # c_d and c_l histories
print(coef["c_d"][-1], result.pressure["delta_p"][-1])
```

Cases analyse a `CoreResult` the same way whichever core produced it.

## Adding a core

A core is an object with a `name`, `supports(case)` and `run(case, resolution, t_end=None, **options)`
(`fluidcraft.core.contract.Core`). A module that defines `CORE` registers it: either a module of the package
`fluidcraft.core`, or a module of another installed package named by an entry point of the group
`fluidcraft.cores`:

```toml
[project.entry-points."fluidcraft.cores"]
spectral = "my_package.spectral_core"
```

A core that runs catalogue cases also defines `CATALOGUE_BLOCKS`, the path of a JSON file
`{"blocks": {<catalogue id>: <block>}}`. Each block holds the fields that replace the entry's own when the entry
is seen through the core (`bench_case`, `entry`, `status`, `solver_path`, `validated`, `misses`, `certify`, and
optionally `knobs`, `grids`, `cost`, `speed`), with `entry` reading `fluidcraft --core <name> score <bench case>`.
`fluidcraft.harness.catalogue.load` adds the blocks of every registered core to the catalogue, so `--core`, the
certificates and the agent tools reach the core with no other change.
