"""The Python interface of SAPIC: parameters, the `Simulation` loop and its `Output`.

The parameter classes (`sapic.parameters`) and `Output` (also read from SAPIC's HDF5 dumps,
`Output.from_dumps`) work on their own. `Simulation` needs the compiled
SAPIC, which is not released yet; without it, using `Simulation` raises an ImportError that says so.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from sapic import parameters
from sapic.output import Output
from sapic.parameters import CAPABILITIES, Case, Tree

if TYPE_CHECKING:
    from sapic.sim import Simulation, Stage

try:
    __version__ = version("sapic")
except (
    PackageNotFoundError
):  # pragma: no cover - not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "CAPABILITIES",
    "Case",
    "Output",
    "Simulation",
    "Stage",
    "Tree",
    "parameters",
]


def __getattr__(name: str) -> Any:
    """Import `Simulation` and `Stage` on first use: they need the compiled core."""
    if name in ("Simulation", "Stage"):
        from sapic import sim

        return getattr(sim, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
