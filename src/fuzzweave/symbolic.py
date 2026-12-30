"""Typed, bounded symbolic regression. No arbitrary code execution."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random
from statistics import fmean

from .core import _name, _number, _reject, _unique
from .search import Result, Search, evolve

UNARY = {
    "sin": math.sin,
    "cos": math.cos,
    "log": math.log,
    "exp": math.exp,
    "sqrt": math.sqrt,
}
SIG: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(UNARY, ("real",)),
    "add": ("real", "real"),
    "sub": ("real", "real"),
    "mul": ("real", "real"),
    "div": ("real", "real"),
    "lt": ("real", "real"),
    "if": ("bool", "real", "real"),
    "var": (),
    "const": (),
}


@dataclass(frozen=True, slots=True)
class Expr:
    op: str
    args: tuple[Expr, ...] = ()
    value: str | float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        if self.op not in SIG or tuple(a.kind for a in self.args) != SIG[self.op]:
            raise ValueError("unknown operator or type mismatch")
        if self.op == "var":
            if not isinstance(self.value, str):
                raise TypeError("expected name")
            _name(self.value)
        elif self.op == "const":
            if not isinstance(self.value, (float, int)):
                raise TypeError("expected number")
            object.__setattr__(self, "value", _number(self.value))
        elif self.value is not None:
            raise ValueError("unexpected literal")

    @property
    def kind(self) -> str:
        return "bool" if self.op == "lt" else "real"

    @property
    def size(self) -> int:
        return 1 + sum(a.size for a in self.args)

    @property
    def depth(self) -> int:
        return 1 + max((a.depth for a in self.args), default=0)

    def predict(self, row: Mapping[str, float]) -> float:
        if self.op == "var":
            return _number(row[str(self.value)])
        if self.op == "const":
            assert isinstance(self.value, float)
            return self.value
        a = self.args[0].predict(row)
        if self.op in UNARY:
            return _number(UNARY[self.op](a))
        if self.op == "if":
            return self.args[1 if a else 2].predict(row)
        b = self.args[1].predict(row)
        if self.op == "lt":
            return float(a < b)
        if self.op == "div":
            return _number(a / b) if abs(b) > 1e-12 else 1.0
        if self.op == "mul":
            return _number(a * b)
        return _number(a + b if self.op == "add" else a - b)

    def simplify(self) -> Expr:
        if not self.args:
            return self
        xs = tuple(a.simplify() for a in self.args)
        if self.op == "if" and xs[1] == xs[2]:
            return xs[1]
        if self.op in ("add", "sub") and xs[1] == Expr("const", value=0.0):
            return xs[0]
        if self.op in ("mul", "div") and xs[1] == Expr("const", value=1.0):
            return xs[0]
        node = Expr(self.op, xs)
        if node.kind == "real" and all(x.op == "const" for x in xs):
            return Expr("const", value=node.predict({}))
        return node

    def formula(self) -> str:
        if self.op == "var":
            return f"row[{self.value!r}]"
        if self.op == "const":
            return repr(self.value)
        xs = [a.formula() for a in self.args]
        if self.op in UNARY:
            return f"{self.op}({xs[0]})"
        if self.op == "if":
            return f"({xs[1]} if {xs[0]} else {xs[2]})"
        if self.op == "div":
            return f"protected_div({xs[0]}, {xs[1]})"
        symbol = {"add": "+", "sub": "-", "mul": "*", "lt": "<"}[self.op]
        return f"({xs[0]} {symbol} {xs[1]})"

    def to_json(self) -> str:
        def encode(node: Expr) -> list[object]:
            return [node.op, node.value, [encode(x) for x in node.args]]

        return json.dumps(["expr/1", encode(self)])

    @classmethod
    def from_json(cls, text: str) -> Expr:
        version, tree = json.loads(
            text, object_pairs_hook=_unique, parse_constant=_reject
        )
        if version != "expr/1":
            raise ValueError("unknown expression version")

        def decode(raw: object, depth: int) -> Expr:
            if (
                depth > 32
                or not isinstance(raw, list)
                or len(raw) != 3
                or not isinstance(raw[2], list)
            ):
                raise ValueError("invalid tree")
            return cls(
                raw[0], tuple(decode(child, depth + 1) for child in raw[2]), raw[1]
            )

        return decode(tree, 1)


def discover(
    rows: Sequence[Mapping[str, float]],
    targets: Sequence[float],
    *,
    config: Search,
    max_depth: int = 5,
    penalty: float = 0.001,
    constants: Sequence[float] = (-1.0, 0.0, 1.0, 2.0),
    initial: Sequence[Expr] = (),
    unary: Sequence[str] = (),
) -> Result[Expr]:
    """Minimize mean square error plus a charge per node."""
    if (
        not rows
        or not rows[0]
        or len(rows) != len(targets)
        or not 1 <= max_depth <= 10
        or _number(penalty) < 0
    ):
        raise ValueError("invalid dataset or settings")
    if any(op not in UNARY for op in unary):
        raise ValueError("unsupported unary")
    names = tuple(sorted(rows[0]))
    for row in rows:
        if set(row) != set(names):
            raise ValueError("inconsistent columns")
        for value in row.values():
            _number(value)
    for t in targets:
        _number(t)
    terminals = [Expr("var", value=k) for k in names] + [
        Expr("const", value=v) for v in constants
    ]
    if any(x.depth > max_depth or x.kind != "real" for x in initial):
        raise ValueError("invalid seed tree")

    def grow(rng: Random, d: int, kind: str = "real") -> Expr:
        if kind == "bool":
            op = "lt"
        elif d <= 1 or rng.random() < 0.3:
            return rng.choice(terminals)
        else:
            op = rng.choice(
                ["add", "sub", "mul", "div", *unary] + (["if"] if d >= 3 else [])
            )
        return Expr(op, tuple(grow(rng, d - 1, k) for k in SIG[op]))

    def edit(tree: Expr, rng: Random, d: int) -> Expr:
        if not tree.args or rng.random() < 0.25:
            return grow(rng, d, tree.kind)
        i = rng.randrange(len(tree.args))
        return Expr(
            tree.op,
            tuple(
                edit(a, rng, d - 1) if j == i else a for j, a in enumerate(tree.args)
            ),
        )

    def objective(tree: Expr) -> float:
        try:
            return _number(
                fmean(
                    (tree.predict(row) - y) ** 2
                    for row, y in zip(rows, targets, strict=True)
                )
                + penalty * tree.size
            )
        except OverflowError, ValueError:
            return 1.7976931348623157e308

    return evolve(
        objective,
        create=lambda rng: grow(rng, max_depth),
        mutate=lambda x, rng: edit(x, rng, max_depth),
        config=config,
        initial=initial,
    )
