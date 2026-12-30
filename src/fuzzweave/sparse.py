"""Sparse rules, structure learning and acyclic composition."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import fsum, prod
from random import Random

from .core import (
    Axis,
    Explanation,
    Match,
    Model,
    Rule,
    _name,
    _number,
    _reject,
    _unique,
)
from .search import Result, Search, evolve


@dataclass(frozen=True, slots=True)
class Sparse:
    axes: tuple[Axis, ...]
    rules: tuple[Rule, ...]
    fallback: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "rules", tuple(self.rules))
        object.__setattr__(self, "fallback", _number(self.fallback))
        if not self.axes or len({a.name for a in self.axes}) != len(self.axes):
            raise ValueError("invalid axes")
        if len({r.when for r in self.rules}) != len(self.rules):
            raise ValueError("duplicate rule")
        for r in self.rules:
            if any(
                label not in a.labels
                for label, a in zip(r.when, self.axes, strict=True)
            ):
                raise ValueError("unknown label")

    def explain(self, inputs: Mapping[str, float]) -> Explanation:
        if set(inputs) != {a.name for a in self.axes}:
            raise ValueError("input mismatch")
        weights = [dict(a.memberships(inputs[a.name])) for a in self.axes]
        active = []
        for rule in self.rules:
            w = prod(m.get(k, 0.0) for m, k in zip(weights, rule.when, strict=True))
            if w:
                active.append((rule, w))
        total = fsum(w for _, w in active)
        matches = tuple(Match(r, w / total) for r, w in active)
        return Explanation(
            fsum(m.contribution for m in matches) if matches else self.fallback, matches
        )

    def predict(self, inputs: Mapping[str, float]) -> float:
        return self.explain(inputs).output

    def to_json(self) -> str:
        return json.dumps(
            {
                "schema": "sparse/1",
                "axes": [[a.name, a.knots, a.labels] for a in self.axes],
                "rules": [[r.when, r.value] for r in self.rules],
                "fallback": self.fallback,
            },
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> Sparse:
        data = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject)
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "axes", "rules", "fallback"}
            or data["schema"] != "sparse/1"
        ):
            raise ValueError("invalid schema")
        return cls(
            tuple(Axis(*a) for a in data["axes"]),
            tuple(Rule(*r) for r in data["rules"]),
            data["fallback"],
        )


def prune(
    model: Model,
    loss: Callable[[Sparse], float],
    *,
    penalty: float,
    fallback: float,
    config: Search,
) -> Result[Sparse]:
    """Evolve rule inclusion with a charge per retained rule."""
    if _number(penalty) < 0:
        raise ValueError("negative penalty")
    rules = model.rules

    def decode(mask: tuple[bool, ...]) -> Sparse:
        return Sparse(
            model.axes,
            tuple(r for r, keep in zip(rules, mask, strict=True) if keep),
            fallback,
        )

    def mutate(mask: tuple[bool, ...], rng: Random) -> tuple[bool, ...]:
        j = rng.randrange(len(mask))
        return tuple(not v if i == j else v for i, v in enumerate(mask))

    result = evolve(
        lambda mask: loss(decode(mask)) + penalty * sum(mask),
        create=lambda rng: tuple(rng.random() < 0.5 for _ in rules),
        mutate=mutate,
        initial=[(True,) * len(rules)],
        config=config,
    )
    return Result(
        decode(result.best), result.loss, result.history, result.evaluations, config
    )


@dataclass(frozen=True, slots=True)
class Hierarchy:
    inputs: tuple[str, ...]
    stages: tuple[tuple[str, Model | Sparse], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(_name(x) for x in self.inputs))
        object.__setattr__(self, "stages", tuple((_name(k), m) for k, m in self.stages))
        known = set(self.inputs)
        if not self.stages or len(known) != len(self.inputs):
            raise ValueError("invalid hierarchy")
        for name, model in self.stages:
            if name in known or any(a.name not in known for a in model.axes):
                raise ValueError("duplicate name or unresolved dependency")
            known.add(name)

    def explain(self, inputs: Mapping[str, float]) -> dict[str, Explanation]:
        if set(inputs) != set(self.inputs):
            raise ValueError("input mismatch")
        state = {k: _number(v) for k, v in inputs.items()}
        traces = {}
        for name, m in self.stages:
            traces[name] = m.explain({a.name: state[a.name] for a in m.axes})
            state[name] = traces[name].output
        return traces

    def predict(self, inputs: Mapping[str, float]) -> float:
        return self.explain(inputs)[self.stages[-1][0]].output

    def to_json(self) -> str:
        return json.dumps(
            [
                "hierarchy/1",
                self.inputs,
                [[name, json.loads(m.to_json())] for name, m in self.stages],
            ],
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> Hierarchy:
        version, inputs, stages = json.loads(
            text, object_pairs_hook=_unique, parse_constant=_reject
        )
        if (
            version != "hierarchy/1"
            or not isinstance(inputs, list)
            or not isinstance(stages, list)
        ):
            raise ValueError("invalid hierarchy")
        models: list[tuple[str, Model | Sparse]] = []
        for name, obj in stages:
            if not isinstance(obj, dict):
                raise TypeError("invalid stage")
            kind = Sparse if obj.get("schema") == "sparse/1" else Model
            models.append((name, kind.from_json(json.dumps(obj))))
        return cls(tuple(inputs), tuple(models))
