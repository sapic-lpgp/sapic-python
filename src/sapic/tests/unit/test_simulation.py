"""The loop of `Simulation`, run against a stand-in engine."""

import sys
import types

import numpy as np
import pytest
from plasma_params import Domain
from plasma_params import Output as OutputParams

from sapic.parameters import (
    Case,
    FieldBCs,
    ParticleBCs,
    Species,
    Timing,
    Tree,
    UnsupportedError,
)
from sapic.tests.unit.fake_engine import FakeEngine


@pytest.fixture
def sim_module(monkeypatch):
    fake = types.ModuleType("sapic._engine")
    fake.Engine = FakeEngine  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sapic._engine", fake)
    monkeypatch.delitem(sys.modules, "sapic.sim", raising=False)
    import sapic
    import sapic.sim as sim

    assert sapic.Simulation is sim.Simulation and sapic.Stage is sim.Stage
    return sim


DOMAIN = Tree(upper_bound=["1 m", "2 m"], level=2)
TIMING = Timing(dt="0.1 ns", num_steps=6)


def test_the_loop_runs_the_stages_in_order(sim_module):
    sim = sim_module.Simulation(DOMAIN, TIMING)
    assert sim.dt == pytest.approx(1e-10)
    assert sim.size == (1.0, 2.0)
    assert sim._engine.size == (1.0, 2.0) and sim._engine.level == 2
    assert sim.field_bcs == FieldBCs.periodic(2)
    assert sim.case.particle_bcs == ParticleBCs.periodic(2)
    seen = []
    sim.stages.insert(1, ("mine", lambda s: seen.append(s.iteration)))
    sim.run(4, callback=lambda s: seen.append(("cb", s.iteration)), every=2)
    assert sim.iteration == 4
    assert sim.time == pytest.approx(4e-10)
    assert seen[0] == 0 and ("cb", 2) in seen and ("cb", 4) in seen
    assert sim._engine.calls.count("a") == 4
    sim.run(1)
    assert sim.iteration == 5
    sim.run()  # to the end of the timing
    assert sim.iteration == 6
    sim.run()
    assert sim.iteration == 6
    with pytest.raises(ValueError, match="at least 1"):
        sim.run(1, every=0)


def test_groups_may_be_mappings_and_solver_options_reach_the_engine(sim_module):
    sim = sim_module.Simulation(
        {"upper_bound": "1 mm", "level": 4},  # type: ignore[arg-type]
        {"dt": "1 ns", "t_end": "10 ns"},  # type: ignore[arg-type]
        tolerance=1e-8,
    )
    assert isinstance(sim.domain, Tree) and sim.domain.level == 4
    assert sim.num_steps == 10
    assert sim._engine.options["tolerance"] == 1e-8


def test_species_are_added(sim_module):
    electrons = Species("e-", weight=2.0)
    ions = Species(name="ion", mass=1e-26, charge_number=1, weight=2.0)
    sim = sim_module.Simulation(DOMAIN, TIMING, species=[electrons, ions])
    added = [call for call in sim._engine.calls if call[0] == "species"]
    assert [args[0] for _, args in added] == ["e-", "ion"]
    assert added[0][1][1:] == (electrons.mass, electrons.charge, 2.0)
    with pytest.raises(ValueError, match="added already"):
        sim.add_species(electrons)
    with pytest.raises(ValueError, match="needs a weight"):
        sim.add_species(Species("H+"))
    with pytest.raises(ValueError, match="not periodic on both faces"):
        sim.add_species(
            Species("H+", weight=1.0, particle_bcs=ParticleBCs.absorbing(2))
        )


def test_setup_is_checked_before_the_engine_sees_it(sim_module):
    sim = sim_module.Simulation(
        Tree(upper_bound=1.0, level=2), TIMING, species=[Species("e-", weight=2.0)]
    )
    sim.load("e-", np.array([[0.5, 0.5]]), np.zeros((1, 3)))
    assert ("load", "e-", 1) in sim._engine.calls
    assert sim.n_particles("e-") == 7
    with pytest.raises(KeyError, match="no species"):
        sim.load("e", np.array([[0.5, 0.5]]), np.zeros((1, 3)))
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        sim.load("e-", np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match=r"shape \(1, 3\)"):
        sim.load("e-", np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="outside the box"):
        sim.load("e-", np.array([[2.0, 0.5]]), np.zeros((1, 3)))


def test_the_groups_are_checked_against_sapic(sim_module):
    with pytest.raises(UnsupportedError, match="x/min: dirichlet"):
        sim_module.Simulation(
            DOMAIN,
            TIMING,
            field_bcs=FieldBCs.grounded(2),
            particle_bcs=ParticleBCs.absorbing(2),
        )
    with pytest.raises(ValueError, match="not periodic on both faces"):
        sim_module.Simulation(DOMAIN, TIMING, particle_bcs=ParticleBCs.absorbing(2))
    with pytest.raises(TypeError, match="Tree"):
        sim_module.Simulation(Domain(ndim=2), TIMING)
    with pytest.raises(ValueError, match="timing"):
        sim_module.Simulation(DOMAIN, None)  # type: ignore[arg-type]


def test_a_case_from_a_file(sim_module):
    case = Case(
        domain=DOMAIN,
        timing=TIMING,
        output=OutputParams(every=3, products=["phi"]),
        species=[Species("e-", weight=2.0)],
        field_bcs=FieldBCs.periodic(2),
        particle_bcs=ParticleBCs.periodic(2),
    )
    sim = sim_module.Simulation.from_case(
        Case.from_dict(case.to_dict()), tolerance=1e-8
    )
    assert sim.case == case
    assert sim.output.products == ("phi",)
    assert list(sim.species) == ["e-"]
    with pytest.raises(TypeError, match="sapic.Case"):
        sim_module.Simulation.from_case(DOMAIN)
    with pytest.raises(NotImplementedError, match="random"):
        sim_module.Simulation.from_case(Case(domain=DOMAIN, timing=TIMING, random={}))
    with pytest.raises(UnsupportedError, match="2 velocity components"):
        sim_module.Simulation.from_case(Case(domain=DOMAIN, timing=TIMING, nvel=2))


def test_run_records_and_returns_the_output(sim_module):
    sim = sim_module.Simulation(
        DOMAIN,
        TIMING,
        species=[Species("e-", weight=2.0)],
        output=OutputParams(every=2),
    )
    out = sim.run(3)
    assert out is sim.output
    assert out.times == pytest.approx([0.0, 2e-10, 3e-10])  # start, every 2, end
    out = sim.run()  # to step 6: records 4 and 6
    assert out.times == pytest.approx([0.0, 2e-10, 3e-10, 4e-10, 6e-10])
    sim.run()  # nothing left to run, nothing new to record
    assert len(out.times) == 5
    assert out.keys() == ("Ex", "Ey", "phi", "rho")
    phi = out.evaluate("phi")
    assert phi.dims == ("t", "x", "y") and phi.shape == (5, 4, 4)
    # phi = iteration + x / L_x, and a grid cell takes the mean over its corners
    expected = np.array([0, 2, 3, 4, 6])[:, None] + (np.arange(4) + 0.5)[None, :] / 4
    np.testing.assert_allclose(phi.isel(y=0), expected)
    assert phi.x.values == pytest.approx((np.arange(4) + 0.5) / 4)
    assert phi.y.values == pytest.approx((np.arange(4) + 0.5) / 2)
    assert phi.attrs["units"] == "V" and phi.x.attrs["units"] == "m"
    assert float(out.evaluate("phi", t=-1, x=0.5, y=1.0)) == pytest.approx(6.5)


def test_the_output_in_the_shared_format(sim_module):
    import plasma_data

    sim = sim_module.Simulation(
        DOMAIN, TIMING, species=[Species("e-", weight=2.0)], output_level=0
    )
    out = sim.run(2)
    assert out.evaluate("rho").shape == (3, 2, 2)  # the grid of level 0
    ds = out.dataset()
    assert plasma_data.validate(ds) == []
    assert {"potential", "e_field_x", "e_field_y", "charge_density"} <= set(ds)
    assert ds.attrs["code"] == "sapic" and "species" not in ds.attrs
    assert ds.attrs["mass"] == [Species("e-").mass]
    # the markers: one more each step, padded
    assert ds.sample_x.dims == ("t", "species", "sample") and ds.sizes["sample"] == 3
    assert int(np.isfinite(ds.sample_x.isel(t=0)).sum()) == 1
    snapshot = out.phase_space("e-", t=1)
    assert snapshot.sizes["marker"] == 2 and float(snapshot.vx[0]) == 1.0
    assert float(out.phase_space("e-", t=1.9e-10).t) == pytest.approx(2e-10)
    assert out.phase_space("e-").sizes["marker"] == 3


def test_output_settings_are_checked(sim_module):
    with pytest.raises(NotImplementedError, match="in memory"):
        sim_module.Simulation(DOMAIN, TIMING, output=OutputParams(path="run"))
    with pytest.raises(ValueError, match="no products"):
        sim_module.Simulation(DOMAIN, TIMING, output=OutputParams(products=["chi"]))
    sim = sim_module.Simulation(DOMAIN, TIMING, output=OutputParams(products=["phi"]))
    out = sim.run(1)
    assert (
        out.keys() == ("phi",) and out.dataset(samples=True).sizes.get("sample") is None
    )
    with pytest.raises(KeyError, match="no product"):
        out.evaluate("rho")
    with pytest.raises(KeyError, match="no marker records"):
        out.phase_space("e-")


def test_a_species_added_later_is_padded(sim_module):
    sim = sim_module.Simulation(DOMAIN, TIMING)
    out = sim.run(1)
    assert out._format_samples() is None  # no species
    with pytest.raises(ValueError, match="nothing is recorded"):
        type(out)([Species("e-", weight=1.0)]).phase_space("e-")
    sim.add_species(Species("e-", weight=1.0))
    sim.run(1)
    assert out.phase_space("e-", t=0).sizes["marker"] == 0
    assert out.dataset().sizes["sample"] == 3  # 3 markers at step 2
