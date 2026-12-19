---
title: Quickstart
description: Set up and run a simulation.
---

First, ensure that `sapic` is [installed](/sapic-python/getting-started/installation/). `Simulation` needs the compiled SAPIC, which is not released yet; the parameters work without it.

```python
import sapic
from sapic.parameters import FieldBCs, ParticleBCs, Species, Timing, Tree

sim = sapic.Simulation(
    domain=Tree(upper_bound="1 mm", level=3),
    timing=Timing(dt="0.1 ns", t_end="10 ns"),
    species=[Species("e-", number_density="1e15 m^-3", temperature="3 eV", weight=1e3)],
    field_bcs=FieldBCs.periodic(2),  # the default
    particle_bcs=ParticleBCs.periodic(2),
)
out = sim.run()  # to the end of the timing
phi = out.evaluate("phi", t=-1)  # the potential at the end, on a uniform grid
out.to_netcdf("run.nc")  # the run in the shared output format
```

The groups are the classes of [plasma-params](https://max-models.github.io/plasma-params/), shared with the other plasma codes; `Tree` is SAPIC's domain. `Simulation` gathers them into a `sapic.Case` (`sim.case`), checks them against each other and against `sapic.CAPABILITIES`, and raises one error that lists every problem. A run read from a file starts with `sapic.Simulation.from_case(case)`.

`run` records the fields (`rho`, `phi`, `Ex`, `Ey`) and the markers in memory, at the start, every `output.every` steps (a `plasma_params.Output`) and at the end, and returns them as a `sapic.Output`. It reads like picnic's output, through the same `takeout.RunOutput` interface: `evaluate` puts a field of the tree on a uniform grid at the finest refinement level (or `output_level`), `phase_space` gives the markers, and `dataset` and `to_netcdf` the run in the shared output format.

A run of SAPIC's own executable writes its fields as HDF5 mesh dumps (`mesh/mesh_<iteration>.h5`);
`sapic.Output.from_dumps` reads them into the same `Output`, without the compiled SAPIC:

```python
out = sapic.Output.from_dumps("run/mesh", dt=1e-10)  # the run's time step [s]
out.evaluate("phi", t=-1)
```

See the [API reference](/sapic-python/api/sapic/) for every class.
