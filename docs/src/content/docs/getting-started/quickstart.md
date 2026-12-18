---
title: Quickstart
description: Build the parameters of a run.
---

First, ensure that `sapic` is [installed](/sapic-python/getting-started/installation/).

```python
import astropy.units as u

from sapic.parameters import Dirichlet, FieldBCs, ParticleBCs, Periodic, TreeParams

tree = TreeParams(level=3)
field = FieldBCs(x=(Dirichlet(0.0), Dirichlet(5 * u.kV)), y=Periodic())
particles = ParticleBCs.periodic(2)
```

See the [API reference](/sapic-python/api/sapic/) for every class.
