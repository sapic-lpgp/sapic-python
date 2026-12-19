"""A stand-in for the compiled engine: the interface `Simulation` and `Output` use."""

import numpy as np

#: points per leaf and axis (a 2 x 2 block of cells)
NODES = 3


class FakeEngine:
    """Four leaves of level 1 with ``phi = iteration + x / size_x``, and one marker per species.

    Records what it is asked in ``calls``.
    """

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

    def field_names(self):
        return ["rho", "phi", "Ex", "Ey", "chi"]

    def field_blocks(self, name):
        lx, ly = self.size
        lower = np.array([[i * lx / 2, j * ly / 2] for j in range(2) for i in range(2)])
        upper = lower + [lx / 2, ly / 2]
        x = lower[:, None, None, 0] + np.linspace(0, lx / 2, NODES)[None, None, :]
        values = np.broadcast_to(self.iteration + x / lx, (4, NODES, NODES))
        return lower, upper, np.ones(4, dtype=np.int64), np.array(values)

    def gather(self, obj, root=0):
        return [obj]  # one rank

    def markers(self, name):
        n = self.iteration + 1  # one more marker each step
        positions = np.tile([0.1 * self.size[0], 0.2 * self.size[1], 0.0], (n, 1))
        return positions, np.full((n, 3), float(self.iteration)), np.full(n, 2.0)
