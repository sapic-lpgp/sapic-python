"""The simulation object and the Python loop of its time steps."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from plasma_params import FieldBCs, ParticleBCs, Species, Timing
from plasma_params import Output as OutputParams

from sapic.output import Output
from sapic.parameters import CAPABILITIES, Case, Tree, UnsupportedError

try:
    from sapic._engine import Engine  # pyright: ignore[reportMissingImports]
except (
    ImportError
) as exc:  # the engine comes with the compiled SAPIC, which is not released yet
    raise ImportError(
        "sapic.Simulation needs the compiled SAPIC, which is not released yet."
    ) from exc

#: One stage of a time step: a name and a function of the simulation.
Stage = tuple[str, Callable[["Simulation"], None]]


def _stage(function: Callable[[], None]) -> Callable[[Simulation], None]:
    """Return ``function`` as a stage, which takes the simulation."""
    return lambda sim: function()


class Simulation:
    """A box with particles and the loop over its time steps.

    The parameter groups are those of plasma-params, with `Tree` as the domain::

        Simulation(
            domain=Tree(upper_bound="1 mm", level=3),
            timing=Timing(dt="0.1 ns", t_end="10 ns"),
            species=[Species("e-", weight=1e3)],
        )

    They are gathered into a `Case` (``sim.case``), which checks them against each other and
    against `CAPABILITIES`, so one error lists every problem; boundary conditions left out are
    periodic. A run read from a file starts with `from_case`. The species are added without
    markers: `load` places them.

    ``output`` (a `plasma_params.Output`, default every step) says which products `run` records,
    in memory, and how often: the fields ``rho``, ``phi``, ``Ex``, ``Ey`` and the ``markers``.
    `run` returns the `Output` (``sim.output``), which reads them like picnic's:
    ``sim.run().evaluate("phi", t=-1)``; ``output_level`` is the refinement level of its grid
    (default: the finest leaves).

    `run` is the Python loop; each step calls the functions of `stages` in order, so a stage can be
    inserted, replaced or removed before running:

        sim.stages.insert(3, ("my_step", lambda sim: ...))
    """

    def __init__(  # noqa: D107
        self,
        domain: Tree,
        timing: Timing,
        *,
        species: Sequence[Species] = (),
        field_bcs: FieldBCs | None = None,
        particle_bcs: ParticleBCs | None = None,
        output: OutputParams | None = None,
        output_level: int | None = None,
        tolerance: float = 1e-6,
        max_iterations: int = 20_000,
        quiet: bool = True,
    ) -> None:
        if timing is None:
            raise ValueError("a SAPIC run needs a timing (dt)")
        case = Case(
            domain=domain,
            timing=timing,
            species=species,
            field_bcs=FieldBCs.periodic(2) if field_bcs is None else field_bcs,
            particle_bcs=(
                ParticleBCs.periodic(2) if particle_bcs is None else particle_bcs
            ),
            output=OutputParams() if output is None else output,
        )
        case.check(CAPABILITIES)
        self.case = case
        self.domain: Tree = case.domain
        # Case normalized each group, so none is None
        assert case.field_bcs and case.particle_bcs and case.timing
        assert case.timing.dt is not None and case.timing.num_steps is not None
        self.field_bcs = case.field_bcs
        self.particle_bcs = case.particle_bcs
        self.timing = case.timing
        self.dt: float = case.timing.dt
        self.num_steps: int = case.timing.num_steps
        assert case.output is not None
        if case.output.path is not None:
            raise NotImplementedError(
                "SAPIC keeps its records in memory: give an Output without a path"
            )
        self.output_params: OutputParams = case.output
        self.output = Output(
            (),
            products=case.output.products,
            level=output_level,
            parameters=case.to_dict(),
        )
        self._engine = Engine(
            self.domain.lengths,
            self.domain.level,
            self.dt,
            tolerance=tolerance,
            max_iterations=max_iterations,
            quiet=quiet,
        )
        self.stages: list[Stage] = [
            (name, _stage(function)) for name, function in self._engine.stages
        ]
        self._recorded: int | None = None
        self.species: dict[str, Species] = {}
        for each in case.species:
            self.add_species(each)

    @classmethod
    def from_case(cls, case: Case, **options: Any) -> Simulation:
        """Return the simulation of ``case``, a `sapic.Case` (e.g. read from a file).

        ``options`` are the solver options of the constructor (``tolerance``, ...). The
        random-number group is refused: SAPIC does not read it yet.
        """
        if not isinstance(case, Case):
            raise TypeError(f"case is a sapic.Case, got {case!r}")
        if case.random is not None:
            raise NotImplementedError("SAPIC does not read the case's random group yet")
        if case.nvel != 3:
            raise UnsupportedError("SAPIC", [f"{case.nvel} velocity components"])
        return cls(
            case.domain,
            case.timing,  # pyright: ignore[reportArgumentType]
            species=case.species,
            field_bcs=case.field_bcs,
            particle_bcs=case.particle_bcs,
            output=case.output,
            **options,
        )

    @property
    def size(self) -> tuple[float, ...]:
        """Return the length of the box along each axis [m]."""
        return self.domain.lengths

    # -- setup -----------------------------------------------------------------------------

    def add_species(self, species: Species) -> None:
        """Add a species of markers that each carry ``species.weight`` real particles.

        In 2D the weight counts the real particles per metre of depth (along ``z``).
        """
        if species.name in self.species:
            raise ValueError(f"species {species.name!r} is added already")
        if species.weight is None:
            raise ValueError(f"species {species.name!r} needs a weight in SAPIC")
        CAPABILITIES.check(
            Case(
                domain=self.domain,
                species=[species],
                field_bcs=self.field_bcs,
                particle_bcs=self.particle_bcs,
            )
        )
        self._engine.add_species(
            species.name, species.mass, species.charge, species.weight
        )
        self.species[species.name] = species
        self.output.add_species(species)

    def load(self, name: str, position: np.ndarray, velocity: np.ndarray) -> None:
        """Add markers of species ``name``: `position` is (n, 2) and `velocity` is (n, 3)."""
        if name not in self.species:
            raise KeyError(f"no species {name!r}; added: {sorted(self.species)}")
        position = np.asarray(position, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        if position.ndim != 2 or position.shape[1] != 2:
            raise ValueError(f"position must have shape (n, 2), got {position.shape}")
        if velocity.shape != (len(position), 3):
            raise ValueError(
                f"velocity must have shape ({len(position)}, 3), got {velocity.shape}"
            )
        if np.any(position < 0.0) or np.any(position >= np.asarray(self.size)):
            raise ValueError("position outside the box [0, size)")
        self._engine.load(name, position, velocity)

    # -- running ---------------------------------------------------------------------------

    @property
    def iteration(self) -> int:
        """Return the number of steps taken."""
        return self._engine.iteration

    @property
    def time(self) -> float:
        """Return the simulated time [s], from the timing's ``t_start``."""
        return self.timing.t_start + self.iteration * self.dt

    def n_particles(self, name: str) -> int:
        """Return the number of markers of species ``name`` on this rank."""
        return self._engine.n_particles(name)

    def step(self) -> None:
        """Advance one time step: every stage in order."""
        for _, stage in self.stages:
            stage(self)
        self._engine.finish_step()

    def run(
        self,
        steps: int | None = None,
        callback: Callable[[Simulation], Any] | None = None,
        every: int = 1,
    ) -> Output:
        """Advance `steps` iterations, calling `callback(sim)` after every `every`-th one.

        Without `steps`, run to the end of the case's timing (``num_steps`` in all). Calling
        `run` again continues from where it stopped. The products are recorded at the start,
        every ``output.every`` steps and at the end; the return value is `output`.
        """
        if every < 1:
            raise ValueError("every must be at least 1")
        if steps is None:
            steps = max(self.num_steps - self.iteration, 0)
        self.record()
        for _ in range(steps):
            self.step()
            if self.iteration % self.output_params.every == 0:
                self.record()
            if callback is not None and self.iteration % every == 0:
                callback(self)
        self.record()
        return self.output

    def record(self) -> None:
        """Record the products now, unless this step is recorded already."""
        if self._recorded == self.iteration:
            return
        self.output.record(self._engine, self.time)
        self._recorded = self.iteration
