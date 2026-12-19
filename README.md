# sapic


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/sapic-lpgp/sapic-python/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/sapic-lpgp/sapic-python/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/sapic-lpgp/sapic-python/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/sapic-lpgp/sapic-python/actions/workflows/static_analysis.yml)

The Python interface of SAPIC. Work in progress: the package holds the
parameters and the Python loop; the compiled part is not released yet.

## Install

With [uv](https://docs.astral.sh/uv/), in a clone:

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
```

## Parameters

`Simulation` takes the parameter groups of
[plasma-params](https://github.com/max-models/plasma-params), shared
with the other plasma codes, with SAPIC’s `Tree` (the box and its octree
level) as the domain. It checks them against each other and against what
SAPIC supports, and needs the compiled SAPIC, which is not released yet.

``` python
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

A run read from a file is a `sapic.Case` (the groups together, as one
dictionary): `sapic.Simulation.from_case(case)`.

A run of SAPIC’s own executable writes its fields as HDF5 mesh dumps
(`mesh/mesh_<iteration>.h5`); `sapic.Output.from_dumps` reads them into
the same `Output`, without the compiled SAPIC:

``` python
out = sapic.Output.from_dumps("run/mesh", dt=1e-10)  # the run's time step [s]
out.evaluate("phi", t=-1)
```

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/), type
checking [pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # ruff check, ruff format --check, pyright
make test     # pytest with coverage
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/) (`uvx --from quarto-cli quarto` works
without installing it):

``` bash
make readme
```
