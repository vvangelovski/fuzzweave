"""Complete tensor-product Sugeno tables with piecewise linear partitions."""

import json
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import pairwise, product
from math import fsum, isfinite, prod


def _number(x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (float, int)):
        raise TypeError("expected a real Python number")
    v = float(x)
    if not isfinite(v):
        raise ValueError("non-finite number")
    return v


def _name(x: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError("empty or invalid name")
    return x


def _names(items: Iterable[str]) -> tuple[str, ...]:
    if isinstance(items, (str, bytes)):
        raise TypeError("expected a sequence of names")
    return tuple(_name(x) for x in items)


@dataclass(frozen=True, slots=True)
class Axis:
    """Peaks in physical units. Outside the peaks the endpoint labels saturate."""

    name: str
    knots: tuple[float, ...]
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        _name(self.name)
        xs = tuple(map(_number, self.knots))
        labels = _names(self.labels)
        if len(xs) < 2 or len(labels) != len(xs) or len(set(labels)) != len(xs):
            raise ValueError("each axis needs at least two peaks with unique labels")
        if any(a >= b or not isfinite(b - a) for a, b in pairwise(xs)):
            raise ValueError("peaks must increase with finite gaps")
        object.__setattr__(self, "knots", xs)
        object.__setattr__(self, "labels", labels)

    def _cell(self, x: float) -> tuple[int, float]:
        xs = self.knots
        if x <= xs[0]:
            return 0, 0.0
        if x >= xs[-1]:
            return len(xs) - 2, 1.0
        i = bisect_right(xs, x) - 1
        return i, (x - xs[i]) / (xs[i + 1] - xs[i])

    def memberships(self, x: float) -> tuple[tuple[str, float], ...]:
        i, t = self._cell(_number(x))
        return tuple((self.labels[j], w) for j, w in ((i, 1 - t), (i + 1, t)) if w)


@dataclass(frozen=True, slots=True)
class Rule:
    """One label per axis in model order, with a constant conclusion."""

    when: tuple[str, ...]
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "when", _names(self.when))
        object.__setattr__(self, "value", _number(self.value))
        if not self.when:
            raise ValueError("empty antecedent")


@dataclass(frozen=True, slots=True)
class Match:
    rule: Rule
    weight: float

    @property
    def contribution(self) -> float:
        return self.weight * self.rule.value


@dataclass(frozen=True, slots=True)
class Explanation:
    output: float
    matches: tuple[Match, ...]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _reject(value: str) -> None:
    raise ValueError(f"unsupported JSON constant {value}")


@dataclass(frozen=True, slots=True)
class Model:
    """Immutable dense table. The last axis varies fastest."""

    axes: tuple[Axis, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        if not axes or not all(isinstance(a, Axis) for a in axes):
            raise ValueError("expected one or more axes")
        if len({a.name for a in axes}) != len(axes):
            raise ValueError("duplicate axis")
        values = tuple(map(_number, self.values))
        if len(values) != prod(len(a.knots) for a in axes):
            raise ValueError("incomplete or oversized rule table")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "values", values)

    @classmethod
    def from_rules(cls, axes: Iterable[Axis], rules: Iterable[Rule]) -> Model:
        axes = tuple(axes)
        lookup = {}
        for rule in rules:
            if rule.when in lookup:
                raise ValueError(f"duplicate rule {rule.when}")
            lookup[rule.when] = rule.value
        if len(lookup) != prod(len(a.labels) for a in axes):
            raise ValueError("wrong rule count")
        try:
            return cls(
                axes, tuple(lookup[key] for key in product(*(a.labels for a in axes)))
            )
        except KeyError as exc:
            raise ValueError(f"missing rule {exc}") from exc

    @property
    def rules(self) -> tuple[Rule, ...]:
        return tuple(
            Rule(k, v)
            for k, v in zip(
                product(*(a.labels for a in self.axes)), self.values, strict=True
            )
        )

    def _ordered(self, inputs: Mapping[str, float]) -> tuple[float, ...]:
        if len(inputs) != len(self.axes) or any(
            a.name not in inputs for a in self.axes
        ):
            raise ValueError("expected exactly the declared inputs")
        return tuple(inputs[a.name] for a in self.axes)

    def _matches(self, xs: tuple[float, ...]) -> tuple[Match, ...]:
        terms = [a.memberships(x) for a, x in zip(self.axes, xs, strict=True)]
        matches = []
        for combo in product(*terms):
            index = 0
            for axis, (label, _) in zip(self.axes, combo, strict=True):
                index = index * len(axis.labels) + axis.labels.index(label)
            weight = prod(w for _, w in combo)
            if weight:
                matches.append(
                    Match(Rule(tuple(k for k, _ in combo), self.values[index]), weight)
                )
        return tuple(matches)

    def __call__(self, *xs: float) -> float:
        if len(xs) != len(self.axes):
            raise ValueError("input arity mismatch")
        if len(xs) == 2:
            a, b = self.axes
            i, u = a._cell(_number(xs[0]))
            j, v = b._cell(_number(xs[1]))
            n = len(b.knots)
            k = i * n + j
            z = self.values
            return (1 - u) * ((1 - v) * z[k] + v * z[k + 1]) + u * (
                (1 - v) * z[k + n] + v * z[k + n + 1]
            )
        return fsum(m.contribution for m in self._matches(xs))

    def predict(self, inputs: Mapping[str, float]) -> float:
        return self(*self._ordered(inputs))

    def explain(self, inputs: Mapping[str, float]) -> Explanation:
        xs = self._ordered(inputs)
        return Explanation(self(*xs), self._matches(xs))

    def _lines(self, axis: str) -> Iterable[range]:
        index = tuple(a.name for a in self.axes).index(axis)
        stride = prod(len(a.labels) for a in self.axes[index + 1 :])
        width = stride * len(self.axes[index].labels)
        for start in range(0, len(self.values), width):
            for j in range(start, start + stride):
                yield range(j, j + width, stride)

    def influence(self, axis: str) -> float:
        """Largest output range possible by varying this input alone."""
        return max(
            max(row) - min(row)
            for row in (
                self.values[line.start : line.stop : line.step]
                for line in self._lines(axis)
            )
        )

    def limit(self, axis: str, cap: float) -> Model:
        """Clip each line to a band of width cap anchored at its first value."""
        cap = _number(cap)
        if cap < 0:
            raise ValueError("negative cap")
        z = list(self.values)
        for line in self._lines(axis):
            a = z[line.start]
            for i in line:
                z[i] = min(max(z[i], a - cap), a + cap)
            low = min(z[i] for i in line)
            for i in line:
                z[i] = min(z[i], low + cap)
        return replace(self, values=tuple(z))

    def monotone(self, axis: str, *, increasing: bool = True) -> bool:
        for line in self._lines(axis):
            for i in line[1:]:
                x, y = self.values[i - line.step], self.values[i]
                if x > y if increasing else x < y:
                    return False
        return True

    def to_json(self) -> str:
        return json.dumps(
            {
                "schema": "fuzzweave/1",
                "axes": [
                    {"name": a.name, "knots": a.knots, "labels": a.labels}
                    for a in self.axes
                ],
                "values": self.values,
            },
            allow_nan=False,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, text: str) -> Model:
        obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"schema", "axes", "values"}
            or obj["schema"] != "fuzzweave/1"
        ):
            raise ValueError("unknown model schema")
        if not isinstance(obj["axes"], list) or not isinstance(obj["values"], list):
            raise TypeError("expected arrays")
        axes = []
        for a in obj["axes"]:
            if (
                not isinstance(a, dict)
                or set(a) != {"name", "labels", "knots"}
                or not isinstance(a["labels"], list)
                or not isinstance(a["knots"], list)
            ):
                raise ValueError("invalid axis")
            axes.append(Axis(**a))
        return cls(tuple(axes), tuple(obj["values"]))
