"""The simulation object and the Python loop of its time steps."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from plasma_params.units import to_unit

from sapic.parameters import FieldBCs, ParticleBCs, TreeParams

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


def _require_periodic(bcs_field: FieldBCs, bcs_particles: ParticleBCs) -> None:
    """The box is 2D and doubly periodic so far: say so for any other condition."""
    for name, bcs in (("field", bcs_field), ("particle", bcs_particles)):
        if bcs.ndim != 2:
            raise ValueError(
                f"{name} boundary conditions must cover 2 axes, got {bcs.ndim}"
            )
        for axis in ("x", "y"):
            for side in ("min", "max"):
                kind = bcs.get_bc(axis, side).bc_type
                if kind != "periodic":
                    raise NotImplementedError(
                        f"{name} boundary {axis}/{side} is {kind!r}: only periodic is wired up so far"
                    )


def _stage(function: Callable[[], None]) -> Callable[[Simulation], None]:
    """Return ``function`` as a stage, which takes the simulation."""
    return lambda sim: function()


class Simulation:
    """A box with particles and the loop over its time steps.

    `run` is the Python loop; each step calls the functions of `stages` in order, so a stage can be
    inserted, replaced or removed before running:

        sim.stages.insert(3, ("my_step", lambda sim: ...))
    """

    def __init__(  # noqa: D107
        self,
        size: Sequence[float | str],
        mesh: TreeParams,
        dt: float | str,
        *,
        bcs_field: FieldBCs | None = None,
        bcs_particles: ParticleBCs | None = None,
        tolerance: float = 1e-6,
        max_iterations: int = 20_000,
        quiet: bool = True,
    ) -> None:
        bcs_field = FieldBCs.periodic(2) if bcs_field is None else bcs_field
        bcs_particles = (
            ParticleBCs.periodic(2) if bcs_particles is None else bcs_particles
        )
        _require_periodic(bcs_field, bcs_particles)
        if not isinstance(mesh, TreeParams):
            raise TypeError(f"mesh is a TreeParams, got {mesh!r}")
        self.mesh = mesh
        self.bcs_field = bcs_field
        self.bcs_particles = bcs_particles
        # numbers are in SI; astropy quantities and strings such as "1 m" or "0.1 ns" also work
        self.size = to_unit(size, "m")
        self.dt: float = to_unit(dt, "s")
        self._engine = Engine(
            self.size,
            mesh.level,
            self.dt,
            tolerance=tolerance,
            max_iterations=max_iterations,
            quiet=quiet,
        )
        self.stages: list[Stage] = [
            (name, _stage(function)) for name, function in self._engine.stages
        ]

    # -- setup -----------------------------------------------------------------------------

    def add_species(self, name: str, mass: float, charge: float, weight: float) -> None:
        """A species of macro-particles that all carry the same `weight` (real particles each)."""
        self._engine.add_species(name, mass, charge, weight)

    def load(self, name: str, position: np.ndarray, velocity: np.ndarray) -> None:
        """Add markers: `position` is (n, 2) and `velocity` is (n, 3)."""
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
        """Return the simulated time [s]."""
        return self.iteration * self.dt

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
        steps: int,
        callback: Callable[[Simulation], Any] | None = None,
        every: int = 1,
    ) -> None:
        """Advance `steps` iterations, calling `callback(sim)` after every `every`-th one.

        Calling `run` again continues from where it stopped.
        """
        if every < 1:
            raise ValueError("every must be at least 1")
        for _ in range(steps):
            self.step()
            if callback is not None and self.iteration % every == 0:
                callback(self)
