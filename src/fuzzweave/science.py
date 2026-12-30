"""Dimension-aware basis construction and variable-projection regression."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from random import Random
from typing import Any

from .core import _number
from .pareto import Solution, fronts
from .search import Search, Vector, evolve
from .symbolic import Expr


@dataclass(frozen=True, slots=True)
class Unit:
    powers: tuple[int, ...] = (0,) * 7

    def __post_init__(self) -> None:
        object.__setattr__(self, "powers", tuple(self.powers))
        if len(self.powers) != 7 or any(type(i) is not int for i in self.powers):
            raise ValueError("seven integer SI exponents required")

    def __mul__(self, b: Unit) -> Unit:
        return Unit(tuple(i + j for i, j in zip(self.powers, b.powers, strict=True)))

    def __pow__(self, n: int) -> Unit:
        return Unit(tuple(i * n for i in self.powers))

    def __truediv__(self, b: Unit) -> Unit:
        return self * b**-1


ONE = Unit()
KG = Unit((1, 0, 0, 0, 0, 0, 0))
M = Unit((0, 1, 0, 0, 0, 0, 0))
S = Unit((0, 0, 1, 0, 0, 0, 0))


def dimension(tree: Expr, units: Mapping[str, Unit]) -> Unit:
    if tree.op == "var":
        return units[str(tree.value)]
    if tree.op == "const":
        return ONE
    u = [dimension(a, units) for a in tree.args]
    if tree.op == "mul":
        return u[0] * u[1]
    if tree.op == "div":
        return u[0] / u[1]
    if tree.op == "sqrt":
        if any(x % 2 for x in u[0].powers):
            raise ValueError("fractional dimension")
        return Unit(tuple(x // 2 for x in u[0].powers))
    if tree.op in ("add", "sub", "lt", "if"):
        if u[-1] != u[-2]:
            raise ValueError("incompatible dimensions")
        return ONE if tree.op == "lt" else u[-1]
    if u[0] != ONE:
        raise ValueError("transcendental argument must be dimensionless")
    return ONE


def library(
    units: Mapping[str, Unit], output: Unit, degree: int = 2
) -> tuple[Expr, ...]:
    """Construct only matching monomials and ratios, plus dimensionless transforms."""
    from itertools import combinations_with_replacement

    if not 1 <= degree <= 4:
        raise ValueError("degree must be 1..4")
    names = sorted(units)
    variables = {k: Expr("var", value=k) for k in names}
    candidates = []
    if output == ONE:
        candidates.append(Expr("const", value=1.0))
    for d in range(1, degree + 1):
        for keys in combinations_with_replacement(names, d):
            u = ONE
            for k in keys:
                u = u * units[k]
            if u != output:
                continue
            tree = variables[keys[0]]
            for k in keys[1:]:
                tree = Expr("mul", (tree, variables[k]))
            candidates.append(tree)
    for a in names:
        if units[a] == output == ONE:
            candidates.extend(
                Expr(fn, (variables[a],)) for fn in ("sin", "cos", "exp", "log")
            )
        for b in names:
            if a != b and units[a] / units[b] == output:
                candidates.append(Expr("div", (variables[a], variables[b])))
    return tuple(candidates)


@dataclass(frozen=True)
class Equation:
    terms: tuple[Expr, ...]
    coefficients: Vector
    scores: Vector

    def predict(self, row: Mapping[str, float]) -> float:
        return fsum(
            w * t.predict(row)
            for w, t in zip(self.coefficients, self.terms, strict=True)
        )


def equations(
    rows: Sequence[Mapping[str, float]],
    targets: Vector,
    *,
    units: Mapping[str, Unit],
    output: Unit,
    validation: Sequence[tuple[Mapping[str, float], float]],
    config: Search,
    degree: int = 2,
) -> tuple[Equation, ...]:
    import numpy as np

    if not rows or not validation or len(rows) != len(targets):
        raise ValueError("supply training and validation")
    basis = []
    data = []
    combined = list(rows) + [x for x, _ in validation]
    for t in library(units, output, degree):
        try:
            values = [t.predict(x) for x in combined]
        except ValueError, OverflowError:
            continue
        basis.append(t)
        data.append(values)
    if not basis:
        raise ValueError("no valid terms")
    design = np.asarray(data, dtype=float).T
    y = np.asarray(list(map(_number, targets)))
    test = np.asarray([_number(v) for _, v in validation])
    n = len(rows)
    archive: dict[tuple[int, ...], Equation] = {}

    def objective(indices: tuple[int, ...]) -> float:
        if indices not in archive:
            mat = design[:, indices]
            coef = np.linalg.lstsq(mat[:n], y, rcond=None)[0]
            pred = mat @ coef
            terms = tuple(basis[i] for i in indices)
            scores = (
                float(np.mean((pred[:n] - y) ** 2)),
                float(sum(t.size for t in terms)),
                float(np.linalg.norm(coef)),
                float(np.mean((pred[n:] - test) ** 2)),
            )
            if not all(map(isfinite, scores)):
                raise ValueError("ill-scaled data")
            archive[indices] = Equation(terms, tuple(map(float, coef)), scores)
        return archive[indices].scores[0]

    def create(r: Random) -> tuple[int, ...]:
        return tuple(
            sorted(r.sample(range(len(basis)), r.randint(1, min(len(basis), 4))))
        )

    def mutate(parent: tuple[int, ...], r: Random) -> tuple[int, ...]:
        new = set(parent) ^ {r.randrange(len(basis))}
        return tuple(sorted(new)) or parent

    evolve(objective, create=create, mutate=mutate, config=config)
    candidates = list(archive.values())
    front = fronts(Solution((float(i),), c.scores) for i, c in enumerate(candidates))[0]
    return tuple(candidates[int(s.point[0])] for s in front)


def sympy_cse(tree: Expr) -> Any:
    import sympy as sp  # type: ignore[import-untyped]

    def convert(t: Expr) -> Any:
        if t.op == "var":
            return sp.Symbol(str(t.value), real=True)
        if t.op == "const":
            return sp.Float(t.value)
        xs = [convert(a) for a in t.args]
        if t.op == "div":
            return sp.Piecewise((xs[0] / xs[1], sp.Abs(xs[1]) > 1e-12), (1, True))
        if t.op == "if":
            return sp.Piecewise((xs[1], xs[0]), (xs[2], True))
        if t.op == "lt":
            return xs[0] < xs[1]
        if t.op == "sub":
            return xs[0] - xs[1]
        if t.op == "add":
            return xs[0] + xs[1]
        if t.op == "mul":
            return xs[0] * xs[1]
        return getattr(sp, t.op)(xs[0])

    return sp.cse(sp.simplify(convert(tree)))
