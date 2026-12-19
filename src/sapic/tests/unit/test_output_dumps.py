"""`Output.from_dumps` on mesh dumps written in SAPIC's HDF5 layout (`field::writeHdf5`)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import plasma_data
import pytest
from plasma_params import Species

from sapic import Output

NODES = 3
SIZE = 2.0


def _coord(index: int, level: int) -> int:
    """Encode a leaf index at its level as SAPIC does: the bit-reversed path, shifted by one."""
    path = int(f"{index:0{level}b}"[::-1], 2) if level else 0
    return path << 1


#: the fields of a mesh dump, in SAPIC's order (`PICOutput::writeToFile`)
NAMES = ("rho", "phi", "Ex", "Ey", "density_e-", "markers_e-")
#: the time step of the dumps [s]
DT = 0.5


def _write(path: Path, leaves: list[tuple[int, int, int]], iteration: int) -> None:
    """Write a dump of ``(level, ix, iy)`` leaves: field ``k`` is ``k + iteration + x``."""
    with h5py.File(path, "w") as handle:
        domain = handle.create_group("domain")
        domain.attrs["iteration"] = np.int64(iteration)
        domain.attrs["time"] = iteration * DT
        for key, value in {"size_x": SIZE, "size_y": SIZE}.items():
            domain.attrs[key] = value
        for key in ("n_interior_x", "n_interior_y"):
            domain.attrs[key] = np.int64(NODES)
        levels = np.array([lv for lv, _, _ in leaves], dtype=np.uint32)
        handle["leaves/level"] = levels
        handle["leaves/coord_x"] = np.array(
            [_coord(i, lv) for lv, i, _ in leaves], np.uint32
        )
        handle["leaves/coord_y"] = np.array(
            [_coord(j, lv) for lv, _, j in leaves], np.uint32
        )
        for k, name in enumerate(NAMES):
            blocks = []
            for lv, i, _ in leaves:
                width = SIZE / 2**lv
                x = i * width + np.linspace(0, width, NODES)
                blocks.append(np.tile(k + iteration + x, NODES))  # i fastest, j rows
            handle[f"fields/{k}/data"] = np.array(blocks)
            handle[f"fields/{k}"].attrs["name"] = np.bytes_(name)


LEAVES = [(1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]


@pytest.fixture
def mesh(tmp_path: Path) -> Path:
    """A ``mesh`` folder with iterations 0, 10 and 5, iteration 10 split over two ranks."""
    _write(tmp_path / "mesh_0.h5", LEAVES, 0)
    _write(tmp_path / "mesh_10_0.h5", LEAVES[:2], 10)
    _write(tmp_path / "mesh_10_1.h5", LEAVES[2:], 10)
    _write(tmp_path / "mesh_5.h5", LEAVES, 5)
    (tmp_path / "meanEnergy_0.h5").touch()
    return tmp_path


def test_reads_the_fields_in_order_of_iteration(mesh: Path) -> None:
    out = Output.from_dumps(mesh)

    assert out.keys() == ("Ex", "Ey", "phi", "rho")
    phi = out.evaluate("phi")
    assert phi.dims == ("t", "x", "y")
    np.testing.assert_allclose(phi.t, [0.0, 2.5, 5.0])
    # phi = 1 + iteration + x, cell means on a uniform grid at the leaf level
    x = phi.x.to_numpy()
    for record, iteration in enumerate((0, 5, 10)):
        np.testing.assert_allclose(
            phi[record], 1 + iteration + x[:, None] + 0 * phi.y.to_numpy()
        )
    np.testing.assert_allclose(out.evaluate("rho", t=0)[:, 0], x)
    assert out.evaluate("Ey").attrs["units"] == "V/m"


def test_reads_listed_files_and_the_shared_format(mesh: Path) -> None:
    electron = Species("e-")
    out = Output.from_dumps(
        [mesh / "mesh_5.h5"], species=[electron], parameters={"a": 1}
    )

    assert out.times == [2.5]
    dataset = out.dataset()
    assert plasma_data.validate(dataset) == []
    assert "potential" in dataset
    assert "species" not in dataset.dims  # the dumps have no markers
    with pytest.raises(KeyError, match="no marker records"):
        out.phase_space("e-")


def test_a_single_file(mesh: Path) -> None:
    assert Output.from_dumps(mesh / "mesh_0.h5").times == [0.0]


@pytest.mark.parametrize("name", ["phi_3.h5", "mesh_a.h5"])
def test_refuses_other_files(tmp_path: Path, name: str) -> None:
    (tmp_path / name).touch()
    with pytest.raises(ValueError, match="not a mesh dump"):
        Output.from_dumps([tmp_path / name])


def test_refuses_an_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no mesh dumps"):
        Output.from_dumps(tmp_path)


def test_refuses_a_dump_without_the_fields(tmp_path: Path) -> None:
    _write(tmp_path / "mesh_0.h5", LEAVES, 0)
    with h5py.File(tmp_path / "mesh_0.h5", "a") as handle:
        handle["fields/2"].attrs["name"] = np.bytes_("Bz")
    with pytest.raises(ValueError, match=r"no fields \['Ex'\]"):
        Output.from_dumps(tmp_path)


def test_refuses_a_dump_without_a_time(tmp_path: Path) -> None:
    _write(tmp_path / "mesh_0.h5", LEAVES, 0)
    with h5py.File(tmp_path / "mesh_0.h5", "a") as handle:
        del handle["domain"].attrs["time"]
    with pytest.raises(ValueError, match="need one time"):
        Output.from_dumps(tmp_path)


def test_refuses_ranks_with_different_times(mesh: Path) -> None:
    with h5py.File(mesh / "mesh_10_1.h5", "a") as handle:
        handle["domain"].attrs["time"] = 1.0
    with pytest.raises(ValueError, match="need one time"):
        Output.from_dumps(mesh)
