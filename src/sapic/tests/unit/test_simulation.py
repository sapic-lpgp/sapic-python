"""The loop of `Simulation`, run against a stand-in engine."""

import sys
import types

import numpy as np
import pytest

from sapic import TreeParams
from sapic.parameters import ParticleBCs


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


def test_the_loop_runs_the_stages_in_order(sim_module):
    sim = sim_module.Simulation(("1 m", "2 m"), TreeParams(2), "0.1 ns")
    assert sim.dt == pytest.approx(1e-10)
    assert sim.size == (1.0, 2.0)
    seen = []
    sim.stages.insert(1, ("mine", lambda s: seen.append(s.iteration)))
    sim.run(4, callback=lambda s: seen.append(("cb", s.iteration)), every=2)
    assert sim.iteration == 4
    assert sim.time == pytest.approx(4e-10)
    assert seen[0] == 0 and ("cb", 2) in seen and ("cb", 4) in seen
    assert sim._engine.calls.count("a") == 4
    sim.run(1)
    assert sim.iteration == 5
    with pytest.raises(ValueError, match="at least 1"):
        sim.run(1, every=0)


def test_setup_is_checked_before_the_engine_sees_it(sim_module):
    sim = sim_module.Simulation((1.0, 1.0), TreeParams(2), 1e-10)
    sim.add_species("e", 1.0, -1.0, 2.0)
    sim.load("e", np.array([[0.5, 0.5]]), np.zeros((1, 3)))
    assert ("load", "e", 1) in sim._engine.calls
    assert sim.n_particles("e") == 7
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        sim.load("e", np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match=r"shape \(1, 3\)"):
        sim.load("e", np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="outside the box"):
        sim.load("e", np.array([[2.0, 0.5]]), np.zeros((1, 3)))


def test_only_periodic_walls_and_a_tree(sim_module):
    with pytest.raises(NotImplementedError, match="periodic"):
        sim_module.Simulation(
            (1.0, 1.0), TreeParams(2), 1e-10, bcs_particles=ParticleBCs.absorbing(2)
        )
    with pytest.raises(ValueError, match="2 axes"):
        sim_module.Simulation(
            (1.0, 1.0), TreeParams(2), 1e-10, bcs_particles=ParticleBCs.periodic(1)
        )
    with pytest.raises(TypeError, match="TreeParams"):
        sim_module.Simulation((1.0, 1.0), 2, 1e-10)  # type: ignore[arg-type]
