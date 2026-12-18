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

``` python
from sapic.parameters import FieldBCs, ParticleBCs, TreeParams

tree = TreeParams(level=3)
field = FieldBCs.periodic(2)
particles = ParticleBCs.periodic(2)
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
