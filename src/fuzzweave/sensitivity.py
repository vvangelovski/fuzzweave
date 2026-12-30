"""Extremum witnesses for multilinear models on finite input boxes."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import prod

from .core import Model, _number


@dataclass(frozen=True, slots=True)
class Point:
    inputs: tuple[tuple[str, float], ...]
    output: float


@dataclass(frozen=True, slots=True)
class Envelope:
    minimum: Point
    maximum: Point
    evaluated: int


def envelope(
    model: Model, box: Mapping[str, tuple[float, float]], *, max_points: int = 100000
) -> Envelope:
    """Return attainable extrema over all specified intervals, including interior knots."""
    if type(max_points) is not int or max_points <= 0:
        raise ValueError("invalid evaluation budget")
    names = tuple(a.name for a in model.axes)
    if set(names) != set(box):
        raise ValueError("supply one interval per input")
    choices = []
    for a in model.axes:
        lo, hi = map(_number, box[a.name])
        if lo > hi:
            raise ValueError("reversed interval")
        choices.append(
            (lo, *(x for x in a.knots if lo < x < hi), hi) if lo != hi else (lo,)
        )
    count = prod(map(len, choices))
    if count > max_points:
        raise ValueError(f"box requires {count} points, budget is {max_points}")
    points = product(*choices)
    x = next(points)
    lowest = highest = Point(tuple(zip(names, x, strict=True)), model(*x))
    for xs in points:
        y = model(*xs)
        if y < lowest.output:
            lowest = Point(tuple(zip(names, xs, strict=True)), y)
        if y > highest.output:
            highest = Point(tuple(zip(names, xs, strict=True)), y)
    return Envelope(lowest, highest, count)
