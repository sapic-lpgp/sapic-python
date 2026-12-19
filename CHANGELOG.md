# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `Simulation.run` returns a `sapic.Output`, a `plasma_data.RunOutput` like picnic's output:
  the fields `rho`, `phi`, `Ex`, `Ey` and the markers, recorded in memory at the start, every
  `output.every` steps (`Simulation(output=plasma_params.Output(...))`, also from a case file)
  and at the end. `evaluate` puts a field of the tree on a uniform grid at the finest
  refinement level or `output_level` (`plasma_plots.amr_to_grid`), `phase_space` returns the
  markers of a species, `dataset` and `to_netcdf` the run in the shared output format. The
  leaves and markers of every MPI rank are gathered on rank 0 (`Engine.gather`, over SAPIC's
  own communicator), which holds the whole run; the other ranks record nothing. `rho` is the
  charge density in C/m^3 (the weight of a 2D marker counts the particles per metre of depth). Adds the `plasma-data`, `plasma-plots` and `xarray` dependencies;
  needs the engine's `field_blocks` and `markers` (sapic-lpgp/sapic#163).
- `sapic.Output.from_dumps(mesh_folder)` reads the fields of the HDF5 mesh dumps that
  SAPIC's executable writes (`mesh_<iteration>.h5`, the files of the ranks joined) into a
  `sapic.Output`, by the fields' names and at the time each dump holds (needs the
  `field::Hdf5Metadata` of sapic-lpgp/sapic, which writes them). `sapic.Output` is importable without the
  compiled SAPIC. Adds the `h5py` dependency.

### Changed

- `Simulation` takes the plasma-params groups: `Simulation(domain, timing, species=...,
  field_bcs=..., particle_bcs=...)` replaces `Simulation(size, mesh, dt, bcs_...)`. The domain
  is `sapic.Tree` (a `plasma_params.Domain` from the origin with the octree `level`), replacing
  `TreeParams`. The groups are gathered into a `sapic.Case` (`sim.case`) and checked against
  each other and against `sapic.CAPABILITIES` (2D Cartesian, doubly periodic); boundary
  conditions left out are periodic. `Simulation.from_case(case)` runs a case read from a file.
  Species are `plasma_params.Species` (`add_species(species)`, a weight required), and `run()`
  without `steps` runs to the end of the timing.

### Fixed

- `setup_project.sh` also renames the docs smoke paths (`api/sapic/...` in `docs.yml`), so the
  docs build of a new project no longer looks for the template's API pages.

### Added

- Opt-in scope-profiler regions, as in plasmacoll, wellbalanced and patchwork: `_profiling.py`
  with the package's tag (`sapic`, renamed by `setup_project.sh`), registered on
  import, and an example region on `main`. Off unless the application enables the tag (e.g.
  `scope_profiler.setup(enable_tags=["sapic"])`). Adds the `scope-profiler>=0.7.5`
  dependency.
- `PyPI dependencies` workflow and `scripts/check_pypi_dependencies.py`: on every pull request to
  `main`, fail if a dependency is a direct reference (`name @ git+https://...`), is not on PyPI, or
  has a version range that no release satisfies, instead of failing the release after the merge.

### Changed

- `__version__` is read from the installed package metadata (`importlib.metadata`), not hardcoded,
  so it can no longer disagree with `pyproject.toml` (a hardcoded one went stale in releases).

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
