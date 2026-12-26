"""mr.compass: a search over whole numbers."""

import itertools
import math

import mrlang as mr
import pytest


def bowl(centre, weights=None):
    weights = weights or [1.0] * len(centre)
    calls = []

    def cost(point):
        calls.append(point)
        return sum(
            w * (x - c) ** 2 for x, c, w in zip(point, centre, weights, strict=False)
        )

    return cost, calls


def test_a_small_lattice_is_walked_whole():
    # Two valleys: only walking every point finds the deeper one from the
    # shallow one's floor.
    def cost(point):
        (x,) = point
        return min((x - 3) ** 2 + 1.0, 4.0 * (x - 20) ** 2)

    found = mr.compass(cost, [3], [0], [30])
    assert found.point == (20,) and found.cost == 0.0
    assert found.exhaustive and found.evaluations == 31


def test_a_large_lattice_is_searched_by_steps_that_halve():
    cost, calls = bowl((137, -42, 7), weights=(1.0, 3.0, 0.5))
    found = mr.compass(
        cost, [0, 0, 0], [-500, -500, -500], [500, 500, 500], evaluations=400
    )
    assert found.point == (137, -42, 7) and found.cost == 0.0
    assert not found.exhaustive and found.evaluations == len(calls) < 150
    # No point is asked for twice.
    assert len(set(calls)) == len(calls)


def test_the_end_is_a_point_no_neighbour_improves():
    # Whole numbers coupled through a product: every single move from the end
    # costs more.  It is not the best there is, (18, 20), which only moving
    # both at once would reach: the search promises no more than this.
    def cost(point):
        x, y = point
        return (x * y - 360) ** 2 + (x - y) ** 2

    found = mr.compass(cost, [1, 1], [1, 1], [200, 200], evaluations=300)
    for index, move in itertools.product(range(2), (-1, 1)):
        beside = list(found.point)
        beside[index] += move
        assert cost(beside) >= found.cost
    assert found.cost <= cost((1, 1))


def test_the_budget_and_the_points_not_allowed():
    cost, calls = bowl((900,))
    found = mr.compass(cost, [0], [0], [1000], evaluations=5)
    assert found.evaluations == len(calls) == 5
    assert found.cost == min(cost(point) for point in list(calls))

    # Infinity marks what is not allowed; a start that is the only allowed
    # point is returned.
    def walled(point):
        return 0.0 if point == (4,) else math.inf

    assert mr.compass(walled, [4], [0], [9]).point == (4,)
    assert mr.compass(walled, [4], [0], [900], evaluations=20).point == (4,)
    # Never worse than the start.
    assert mr.compass(lambda p: -abs(p[0] - 5), [5], [0], [10]).cost <= 0.0
    with pytest.raises(ValueError, match="within low and high"):
        mr.compass(cost, [11], [0], [10])
    with pytest.raises(ValueError, match="same unknowns"):
        mr.compass(cost, [1, 2], [0], [10])
    with pytest.raises(ValueError, match="at least 1"):
        mr.compass(cost, [1], [0], [10], evaluations=0)
