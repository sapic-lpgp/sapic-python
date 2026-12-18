"""The loop of `Simulation`, run against a stand-in engine."""

import sys
import types

import numpy as np
import pytest
from plasma_params import Domain

from sapic.parameters import (
    Case,
    FieldBCs,
    ParticleBCs,
    Species,
    Timing,
    Tree,
    UnsupportedError,
)


class FakeEngine:
    """The interface `Simulation` expects of the engine, recording what it is asked."""

    def __init__(self, size, level, dt, **options):
        self.size, self.level, self.dt, self.options = size, level, dt, options
        self.iteration = 0
        self.calls = []
        self.stages = [(name, lambda n=name: self.calls.append(n)) for name in "abc"]

    def add_species(self, *args):
        self.calls.append(("species", args))

    def load(self, name, position, velocity):
        self.calls.append(("load", name, len(position)))

    def n_particles(self, name):
        return 7

    def finish_step(self):
        self.iteration += 1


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
        species=[Species("e-", weight=2.0)],
        field_bcs=FieldBCs.periodic(2),
        particle_bcs=ParticleBCs.periodic(2),
    )
    sim = sim_module.Simulation.from_case(
        Case.from_dict(case.to_dict()), tolerance=1e-8
    )
    assert sim.case == case
    assert list(sim.species) == ["e-"]
    with pytest.raises(TypeError, match="sapic.Case"):
        sim_module.Simulation.from_case(DOMAIN)
    with pytest.raises(NotImplementedError, match="random"):
        sim_module.Simulation.from_case(Case(domain=DOMAIN, timing=TIMING, random={}))
    with pytest.raises(UnsupportedError, match="2 velocity components"):
        sim_module.Simulation.from_case(Case(domain=DOMAIN, timing=TIMING, nvel=2))
