"""The output of a SAPIC run: `Output`, read like every code's output (`takeout.RunOutput`).

`Simulation.run` records the fields on the leaves of the tree and the markers of each species,
in memory, at the steps the run's `plasma_params.Output` asks for, and returns the `Output`.
The records keep the tree as it was; reading a field puts it on a uniform grid of one
refinement level (`plasma_plots.amr_to_grid`: a grid cell in a coarser leaf takes its value, a
grid cell over finer leaves their area-weighted mean), so that a SAPIC run reads like a picnic
run: ``out.evaluate("phi", t=-1, x=0.5)``, ``out.dataset()`` in the shared format.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import takeout
from plasma_params import Species

if TYPE_CHECKING:
    import xarray as xr

#: the units of SAPIC's fields
FIELD_UNITS = {"rho": "C/m^3", "phi": "V", "Ex": "V/m", "Ey": "V/m"}
#: the product of the markers of every species
MARKERS = "markers"
#: the products a SAPIC run can record
PRODUCTS = (*FIELD_UNITS, MARKERS)


@dataclass(frozen=True)
class _Blocks:
    """One field on the leaves of one record: corners, levels and ``(n, ny, nx)`` values."""

    lower: np.ndarray
    upper: np.ndarray
    levels: np.ndarray
    values: np.ndarray


class Output(takeout.RunOutput):
    """The records of a SAPIC run, kept in memory.

    `keys` are SAPIC's field names (``rho``, ``phi``, ``Ex``, ``Ey``); `evaluate` returns one
    as ``(t, x, y)`` on a uniform grid at ``level`` (default: the finest leaves of the run), with
    the cell centres as coordinates. `phase_space` returns the recorded markers of a species.
    `dataset` names the fields as the shared format does (``potential``, ``e_field_x``, ...).
    The records are those of this MPI rank's leaves.
    """

    format_names = {
        "phi": "potential",
        "Ex": "e_field_x",
        "Ey": "e_field_y",
        "rho": "charge_density",
    }

    def __init__(
        self,
        species: Sequence[Species],
        products: Sequence[str] | None = None,
        level: int | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Record ``products`` (default: all of `PRODUCTS`) of a run of ``species``.

        ``parameters`` is the run's configuration (``Case.to_dict()``), kept in the provenance.
        """
        products = PRODUCTS if products is None else tuple(products)
        unknown = sorted(set(products) - set(PRODUCTS))
        if unknown:
            raise ValueError(
                f"SAPIC has no products {unknown}; it has {list(PRODUCTS)}"
            )
        self.products = products
        self.level = level
        self._species = {s.name: s for s in species}
        self._parameters = parameters
        self.times: list[float] = []
        self._fields: dict[str, list[_Blocks]] = {
            name: [] for name in products if name in FIELD_UNITS
        }
        self._markers: dict[str, list[tuple[np.ndarray, ...]]] = {
            name: [] for name in self._species
        }

    def add_species(self, species: Species) -> None:
        """Record the markers of ``species`` too, from the next record on."""
        self._species[species.name] = species
        self._markers[species.name] = [
            (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)) for _ in self.times
        ]

    def record(self, engine: Any, time: float) -> None:
        """Copy the products from ``engine`` (`sapic._engine.Engine`) at ``time`` [s]."""
        self.times.append(float(time))
        for name, records in self._fields.items():
            records.append(_Blocks(*engine.field_blocks(name)))
        if MARKERS in self.products:
            for name, records in self._markers.items():
                records.append(engine.markers(name))

    # takeout.RunOutput ---------------------------------------------------#

    def keys(self) -> tuple[str, ...]:
        """Return the recorded fields, sorted."""
        return tuple(sorted(self._fields)) if self.times else ()

    def _grid_level(self) -> int:
        """Return the level of the grid: ``level``, or the finest leaves of every record."""
        if self.level is not None:
            return self.level
        return max(int(b.levels.max()) for r in self._fields.values() for b in r)

    def _read(self, name: str) -> xr.DataArray:
        """Return the field ``name`` of every record on the uniform grid, as ``(t, x, y)``."""
        if name not in self.keys():
            raise KeyError(f"no product {name!r}; available: {list(self.keys())}")
        import plasma_plots
        import xarray as xr

        level = self._grid_level()
        grids = [
            plasma_plots.amr_to_grid(
                plasma_plots.AMRDump(
                    cells=plasma_plots.amr_cells(
                        lower=b.lower, upper=b.upper, levels=b.levels
                    ),
                    fields={name: b.values},
                    n_interior=(b.values.shape[2], b.values.shape[1]),
                ),
                name,
                level=level,
            )
            for b in self._fields[name]
        ]
        array = xr.concat(grids, dim="t").transpose("t", "x", "y")
        array = array.assign_coords(t=np.asarray(self.times))
        array.attrs = {"units": FIELD_UNITS[name]}
        array.t.attrs.update(units="s", long_name="time")
        for axis in ("x", "y"):
            array[axis].attrs = {"units": "m"}
        return array.rename(name)

    @property
    def attrs(self) -> dict[str, Any]:
        """Return the species, their masses and charges, and the provenance of the run."""
        names = list(self._species)
        parameters = None if self._parameters is None else json.dumps(self._parameters)
        return {
            "species": names,
            "mass": [self._species[n].mass for n in names],
            "charge": [self._species[n].charge for n in names],
            **takeout.provenance("sapic", parameters),
        }

    def _format_samples(self) -> xr.Dataset | None:
        """Return the recorded markers as ``(t, species, sample)`` variables."""
        if MARKERS not in self.products or not self._markers or not self.times:
            return None
        import xarray as xr

        size = max(
            (len(w) for records in self._markers.values() for _, _, w in records),
            default=0,
        )
        per_species = []
        for records in self._markers.values():
            per_record = [
                takeout.marker_samples(
                    None, positions[:, :2].T, velocities.T, weights, num_samples=size
                ).assign_coords(t=time)
                for time, (positions, velocities, weights) in zip(
                    self.times, records, strict=True
                )
            ]
            per_species.append(xr.concat(per_record, dim="t"))
        return xr.concat(
            per_species,
            dim=xr.DataArray(list(self._markers), dims="species", name="species"),
        ).transpose("t", "species", "sample")

    # Markers -------------------------------------------------------------#

    def phase_space(self, species: str, t: int | float = -1) -> xr.Dataset:
        """Return the recorded markers of ``species`` at one record as a Dataset.

        The variables are ``x``, ``y`` [m], ``vx``, ``vy``, ``vz`` [m/s] and ``w`` (real
        particles per marker) over a ``marker`` dimension, the time the scalar coordinate
        ``t``. ``t`` is a record index (default: the last) or a time (the nearest record).
        """
        import xarray as xr

        if MARKERS not in self.products or species not in self._markers:
            raise KeyError(f"no marker records of {species!r}")
        if not self.times:
            raise ValueError("nothing is recorded yet")
        if isinstance(t, (float, np.floating)):
            index = int(np.abs(np.asarray(self.times) - t).argmin())
        else:
            index = range(len(self.times))[int(t)]
        positions, velocities, weights = self._markers[species][index]
        columns = {
            "x": (positions[:, 0], "m"),
            "y": (positions[:, 1], "m"),
            "vx": (velocities[:, 0], "m/s"),
            "vy": (velocities[:, 1], "m/s"),
            "vz": (velocities[:, 2], "m/s"),
            "w": (weights, "1"),
        }
        dataset = xr.Dataset(
            {k: ("marker", v, {"units": u}) for k, (v, u) in columns.items()},
            coords={"marker": np.arange(len(weights)), "t": self.times[index]},
        )
        dataset.attrs["species"] = species
        return dataset
