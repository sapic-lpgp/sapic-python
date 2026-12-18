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
sim.run()  # to the end of the timing
```

The groups are the classes of [plasma-params](https://max-models.github.io/plasma-params/), shared with the other plasma codes; `Tree` is SAPIC's domain. `Simulation` gathers them into a `sapic.Case` (`sim.case`), checks them against each other and against `sapic.CAPABILITIES`, and raises one error that lists every problem. A run read from a file starts with `sapic.Simulation.from_case(case)`.

See the [API reference](/sapic-python/api/sapic/) for every class.
