"""The parameters work without the compiled core."""

import importlib.util

import pytest
from plasma_params.testing import assert_roundtrip

import sapic
from sapic.parameters import (
    CAPABILITIES,
    Case,
    FieldBCs,
    InitialLoading,
    ParticleBC,
    ParticleBCs,
    Species,
    Timing,
    Tree,
    UnsupportedError,
)


def test_tree_roundtrip_and_validation():
    tree = Tree(upper_bound=["1 mm", "2 mm"], level=4)
    assert tree.lengths == pytest.approx((1e-3, 2e-3))
    assert_roundtrip(tree)
    assert Tree.from_dict({"level": 2}).level == 2
    assert Tree.json_schema()["properties"]["level"]["minimum"] == 0
    with pytest.raises(ValueError, match="non-negative"):
        Tree(level=-1)
    with pytest.raises(ValueError, match="integer"):
        Tree(level=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2 axes"):
        Tree(ndim=3)
    with pytest.raises(ValueError, match="origin"):
        Tree(lower_bound=0.5, upper_bound=1.0)
    with pytest.raises(ValueError, match="unknown parameter"):
        Tree.from_dict({"levels": 2})


def periodic_case(**changes):
    params = {
        "domain": Tree(upper_bound="1 mm", level=3),
        "timing": Timing(dt="0.1 ns", num_steps=10),
        "species": [Species("e-", weight=1e3)],
        "field_bcs": FieldBCs.periodic(2),
        "particle_bcs": ParticleBCs.periodic(2),
    }
    return Case(**{**params, **changes})


def test_a_case_reads_its_domain_as_a_tree():
    case = periodic_case()
    case.check(CAPABILITIES)
    again = Case.from_dict(case.to_dict())
    assert isinstance(again.domain, Tree) and again.domain.level == 3
    assert again.to_dict() == case.to_dict()
    assert "level" in Case.json_schema()["properties"]["domain"]["properties"]


def test_capabilities_list_every_missing_feature():
    case = periodic_case(
        domain=Tree(upper_bound="1 mm"),
        field_bcs=FieldBCs.grounded(2),
        particle_bcs=ParticleBCs.absorbing(2),
        species=[Species("e-", weight=1.0, loading=InitialLoading(quiet=True))],
    )
    with pytest.raises(UnsupportedError) as error:
        case.check(CAPABILITIES)
    problems = "\n".join(error.value.problems)
    assert "field boundary x/min: dirichlet" in problems
    assert "particle boundary y/max" in problems
    assert "quiet start" in problems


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
