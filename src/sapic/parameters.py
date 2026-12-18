"""The parameters SAPIC accepts: import them from here.

The classes shared with the other plasma codes come from `plasma_params`; `TreeParams` is SAPIC's
own. A new parameter group is a `Params` dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass

from plasma_params import (
    Dirichlet,
    FaceProfile,
    FieldBCs,
    Neumann,
    Params,
    ParticleBC,
    ParticleBCs,
    Periodic,
    SymbolicSpaceFunction,
)

__all__ = [
    "Dirichlet",
    "FaceProfile",
    "FieldBCs",
    "Neumann",
    "ParticleBC",
    "ParticleBCs",
    "Params",
    "Periodic",
    "SymbolicSpaceFunction",
    "TreeParams",
]


@dataclass(frozen=True)
class TreeParams(Params):
    """The mesh parameters.

    ``level`` is the refinement level the mesh starts at.
    """

    level: int = 3

    def validate(self) -> None:
        """Check that the level is a non-negative integer."""
        if not isinstance(self.level, int) or self.level < 0:
            raise ValueError(
                f"level must be a non-negative integer, got {self.level!r}"
            )
