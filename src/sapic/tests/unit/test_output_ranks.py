"""`Output.record` over several MPI ranks: the records gathered on rank 0 (`engine.gather`)."""

from __future__ import annotations

from typing import Any

import numpy as np
from plasma_params import Species

from sapic import Output
from sapic.tests.unit.fake_engine import FakeEngine

SIZE = (1.0, 1.0)


class RankEngine(FakeEngine):
    """The leaves ``leaves`` of the fake engine's four on rank 0 of a run with ``others``.

    ``others`` are the engines of the other ranks; with ``root=False`` this engine is a rank
    other than 0, whose `gather` returns nothing.
    """

    def __init__(
        self, leaves: list[int], *others: RankEngine, root: bool = True
    ) -> None:
        super().__init__(SIZE, 1, 1.0)
        self.leaves, self.others, self.root = leaves, others, root

    def field_blocks(self, name: str):
        lower, upper, levels, values = super().field_blocks(name)
        if not self.leaves:  # as the engine returns a rank without leaves
            return (
                np.zeros((0, 2)),
                np.zeros((0, 2)),
                np.zeros(0, np.int64),
                np.zeros(0),
            )
        return (
            lower[self.leaves],
            upper[self.leaves],
            levels[self.leaves],
            values[self.leaves],
        )

    def gather(self, obj: Any, root: int = 0) -> list[Any] | None:
        if not self.root:
            return None
        fields, markers = obj
        return [
            obj,
            *(
                (
                    {name: e.field_blocks(name) for name in fields},
                    {name: e.markers(name) for name in markers},
                )
                for e in self.others
            ),
        ]


def test_rank_zero_holds_the_leaves_and_markers_of_every_rank() -> None:
    whole = Output([Species("e-")])
    whole.record(RankEngine([0, 1, 2, 3]), 0.0)

    split = Output([Species("e-")])
    split.record(RankEngine([0, 1], RankEngine([2, 3]), RankEngine([])), 0.0)

    assert split.times == [0.0]
    np.testing.assert_allclose(split.evaluate("phi"), whole.evaluate("phi"))
    assert (
        len(split.phase_space("e-").marker) == 3
    )  # one marker on each of the three ranks


def test_the_other_ranks_record_nothing() -> None:
    out = Output([Species("e-")])
    out.record(RankEngine([0, 1], root=False), 0.0)
    assert out.times == []
    assert out.keys() == ()


def test_only_the_products_asked_for_are_gathered() -> None:
    out = Output([Species("e-")], products=["phi"])
    out.record(RankEngine([0, 1], RankEngine([2, 3])), 0.5)
    assert out.times == [0.5]
    assert out.keys() == ("phi",)
    assert out.evaluate("phi").shape == (1, 4, 4)
