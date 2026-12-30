"""Explicit fuzzy sets, rule-based inference, interval reduction and coverage."""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, fsum, log, prod

from .core import _number
from .search import Vector


@dataclass(frozen=True, slots=True)
class Term:
    shape: str
    params: Vector

    def __post_init__(self) -> None:
        p = tuple(map(_number, self.params))
        object.__setattr__(self, "params", p)
        if len(p) != {
            "triangle": 3,
            "trapezoid": 4,
            "gaussian": 2,
            "sigmoid": 2,
            "bell": 3,
        }.get(self.shape):
            raise ValueError("shape or arity")
        if self.shape in ("triangle", "trapezoid") and (
            p != tuple(sorted(p)) or p[0] == p[-1]
        ):
            raise ValueError("unordered vertices")
        if self.shape in ("gaussian", "bell") and min(p[1:]) <= 0:
            raise ValueError("positive width and power required")

    def __call__(self, x: float) -> float:
        x = _number(x)
        p = self.params
        if self.shape == "gaussian":
            z = (x - p[0]) / p[1]
            return exp(-0.5 * z * z)
        if self.shape == "sigmoid":
            return logistic((x - p[0]) * p[1])
        if self.shape == "bell":
            d = abs(x - p[0]) / p[1]
            return logistic(-2 * p[2] * log(d)) if d else 1.0
        a, b, c, d = p[0], p[1], p[-2], p[-1]
        if x < a or x > d:
            return 0.0
        if b <= x <= c:
            return 1.0
        return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def logistic(x: float) -> float:
    e = exp(-abs(x))
    return 1 / (1 + e) if x >= 0 else e / (1 + e)


@dataclass(frozen=True, slots=True)
class Premise:
    terms: tuple[Term | None, ...]
    conjunction: str = "product"

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", tuple(self.terms))
        if not self.terms or self.conjunction not in ("min", "product"):
            raise ValueError("invalid premise")

    def __call__(self, x: Vector) -> float:
        degrees = [
            term(v) if term else 1.0
            for v, term in zip(map(_number, x), self.terms, strict=True)
        ]
        return min(degrees) if self.conjunction == "min" else prod(degrees)


def mamdani(
    x: Vector,
    rules: Sequence[tuple[Premise, Term]],
    grid: Vector,
    *,
    implication: str = "min",
    aggregation: str = "max",
    defuzz: str = "centroid",
) -> float:
    if len(grid) < 2 or any(
        _number(b) <= _number(a) for a, b in itertools.pairwise(grid)
    ):
        raise ValueError("increasing grid required")
    if (
        implication not in ("min", "product")
        or aggregation not in ("max", "prob_or")
        or defuzz not in ("centroid", "mom")
    ):
        raise ValueError("unsupported operation")
    out = [0.0] * len(grid)
    for premise, term in rules:
        w = premise(x)
        for i, y in enumerate(grid):
            z = min(w, term(y)) if implication == "min" else w * term(y)
            out[i] = max(out[i], z) if aggregation == "max" else out[i] + z - out[i] * z
    peak = max(out)
    if not peak:
        raise ValueError("uncovered output")
    if defuzz == "mom":
        maxima = [y for y, v in zip(grid, out, strict=True) if v == peak]
        return sum(maxima) / len(maxima)
    total = moment = 0.0
    for i in range(1, len(grid)):
        a, b = out[i - 1 : i + 1]
        left = grid[i - 1]
        h = grid[i] - left
        mass = h * (a + b) / 2
        total += mass
        moment += left * mass + h * h * (a + 2 * b) / 6
    return moment / total


def basis(x: Vector, premises: Sequence[Premise]) -> Vector:
    w = [p(x) for p in premises]
    total = fsum(w)
    if not total:
        raise ValueError("uncovered input")
    return tuple(v * s / total for s in w for v in (1.0, *x))


@dataclass(frozen=True, slots=True)
class Sugeno:
    premises: tuple[Premise, ...]
    coefficients: Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "premises", tuple(self.premises))
        object.__setattr__(self, "coefficients", tuple(map(_number, self.coefficients)))
        if (
            not self.premises
            or len({len(p.terms) for p in self.premises}) != 1
            or len(self.coefficients)
            != len(self.premises) * (1 + len(self.premises[0].terms))
        ):
            raise ValueError("one intercept and slope vector per premise")

    def __call__(self, x: Vector) -> float:
        return fsum(
            a * b
            for a, b in zip(basis(x, self.premises), self.coefficients, strict=True)
        )

    @classmethod
    def fit(
        cls, premises: Sequence[Premise], rows: Sequence[Vector], targets: Vector
    ) -> Sugeno:
        import numpy as np

        if not len(rows) or len(rows) != len(targets):
            raise ValueError("bad data")
        coef = np.linalg.lstsq(
            [basis(x, premises) for x in rows], list(map(_number, targets)), rcond=None
        )[0]
        return cls(tuple(premises), tuple(map(float, coef)))


def type2(
    x: Vector, rules: Sequence[tuple[Premise, Premise, float]]
) -> tuple[float, float]:
    """Centroid endpoints for independently variable interval firing strengths."""
    entries = sorted((_number(y), lo(x), hi(x)) for lo, hi, y in rules)
    if any(a > b for _, a, b in entries):
        raise ValueError("inverted firing interval")
    candidates = []
    for cut in range(len(entries) + 1):
        for reverse in (False, True):
            weights = [
                hi if (i < cut) != reverse else lo
                for i, (_, lo, hi) in enumerate(entries)
            ]
            if sum(weights) > 0:
                candidates.append(
                    fsum(w * y for w, (y, _, _) in zip(weights, entries, strict=True))
                    / fsum(weights)
                )
    if not candidates:
        raise ValueError("no support")
    return min(candidates), max(candidates)


@dataclass(frozen=True)
class Inspection:
    rules: tuple[tuple[Premise, float], ...]
    conflicts: tuple[Premise, ...]
    uncovered: tuple[int, ...]


def inspect_rules(
    rules: Sequence[tuple[Premise, float]], rows: Sequence[Vector]
) -> Inspection:
    seen: dict[Premise, float] = {}
    conflicts = set()
    for p, y in rules:
        if p in seen and seen[p] != y:
            conflicts.add(p)
        seen[p] = _number(y)
    return Inspection(
        tuple(dict.fromkeys(rules)),
        tuple(p for p in seen if p in conflicts),
        tuple(i for i, x in enumerate(rows) if not any(p(x) for p in seen)),
    )


def _strongest(terms: Sequence[Term], value: float) -> Term:
    return max(terms, key=lambda term: term(value))


def induce(
    partitions: Sequence[Sequence[Term]], rows: Sequence[Vector], targets: Vector
) -> tuple[tuple[Premise, float], ...]:
    """Select maximal membership per feature, pool matching rows by firing strength."""
    groups: dict[Premise, list[tuple[float, float]]] = {}
    if not rows:
        raise ValueError("empty training set")
    for row, y in zip(rows, targets, strict=True):
        premise = Premise(
            tuple(
                _strongest(terms, value)
                for terms, value in zip(partitions, row, strict=True)
            )
        )
        weight = premise(row)
        if weight == 0:
            raise ValueError("uncovered sample")
        groups.setdefault(premise, []).append((weight, _number(y)))
    return tuple(
        (p, fsum(w * y for w, y in pairs) / fsum(w for w, y in pairs))
        for p, pairs in groups.items()
    )
