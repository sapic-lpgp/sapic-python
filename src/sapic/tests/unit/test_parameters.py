"""The parameters work without the compiled core."""

import importlib.util

import pytest
from plasma_params.testing import assert_roundtrip

import sapic
from sapic.parameters import FieldBCs, ParticleBC, ParticleBCs, TreeParams


def test_tree_params_roundtrip_and_validation():
    assert_roundtrip(TreeParams(level=4))
    assert TreeParams.from_dict({"level": 2}).level == 2
    with pytest.raises(ValueError, match="non-negative"):
        TreeParams(level=-1)
    with pytest.raises(ValueError, match="unknown parameter"):
        TreeParams.from_dict({"levels": 2})


def test_shared_classes_come_from_plasma_params():
    import plasma_params

    assert FieldBCs is plasma_params.FieldBCs
    assert ParticleBCs is plasma_params.ParticleBCs
    assert ParticleBC.KILL.bc_type == "kill"


def test_simulation_needs_the_compiled_sapic():
    if importlib.util.find_spec("sapic._engine") is None:
        with pytest.raises(ImportError, match="not released yet"):
            sapic.Simulation  # noqa: B018
    with pytest.raises(AttributeError):
        sapic.Nothing  # noqa: B018
