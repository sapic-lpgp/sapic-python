"""The parameters SAPIC accepts: import them from here.

The groups shared with the other plasma codes come from `plasma_params`; `Tree` is SAPIC's
domain (the box and its octree level), `Case` a whole run with that domain, and `CAPABILITIES`
what SAPIC supports of the shared parameters, so ``case.check(CAPABILITIES)`` lists every
feature a case uses that SAPIC lacks. A new parameter group is a `Params` dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from plasma_params import (
    Capabilities,
    Dirichlet,
    FaceProfile,
    FieldBCs,
    InitialLoading,
    Neumann,
    Params,
    ParticleBC,
    ParticleBCs,
    Periodic,
    RandomParams,
    Species,
    SymbolicSpaceFunction,
    Timing,
    UnsupportedError,
)
from plasma_params import Case as SharedCase
from plasma_params import Domain as SharedDomain

__all__ = [
    "CAPABILITIES",
    "Capabilities",
    "Case",
    "Dirichlet",
    "FaceProfile",
    "FieldBCs",
    "InitialLoading",
    "Neumann",
    "ParticleBC",
    "ParticleBCs",
    "Params",
    "Periodic",
    "RandomParams",
    "Species",
    "SymbolicSpaceFunction",
    "Timing",
    "Tree",
    "UnsupportedError",
]

#: what SAPIC supports so far: a 2D Cartesian, doubly periodic box
CAPABILITIES = Capabilities(
    code="SAPIC",
    ndim=(2,),
    nvel=(3,),
    coordinates=("cartesian",),
    field_bcs=("periodic",),
    particle_bcs=("periodic",),
    time_dependent_fields=False,
    quiet_start=False,
    perturbations=False,
    jitter=False,
)


@dataclass
class Tree(SharedDomain):
    """SAPIC's box: two axes from the origin to ``upper_bound`` [m], and the octree ``level``.

    ``level`` is the refinement level the mesh starts at::

        Tree(upper_bound=["1 mm", "2 mm"], level=4)
    """

    ndim: int = 2
    level: int = 3

    def validate(self) -> None:
        """Check the box, that it is 2D from the origin, and the level."""
        super().validate()
        if self.ndim != 2:
            raise ValueError(f"a Tree has 2 axes, got ndim={self.ndim}")
        if any(bound != 0.0 for bound in self.lower_bound):
            raise ValueError(
                f"a Tree starts at the origin, got lower_bound={self.lower_bound}"
            )
        if isinstance(self.level, bool) or not isinstance(self.level, int):
            raise ValueError(f"level must be an integer, got {self.level!r}")
        if self.level < 0:
            raise ValueError(f"level must be non-negative, got {self.level}")

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the schema of the file form: 2 axes and a non-negative level."""
        schema = super().json_schema()
        schema["properties"]["ndim"] = {"enum": [2], "default": 2}
        schema["properties"]["level"] = {"type": "integer", "minimum": 0, "default": 3}
        return schema


@dataclass
class Case(SharedCase):
    """A SAPIC run: the shared `plasma_params.Case` with a `Tree` as its domain."""

    group_classes: ClassVar[dict[str, type[Params]]] = {
        **SharedCase.group_classes,
        "domain": Tree,
    }
