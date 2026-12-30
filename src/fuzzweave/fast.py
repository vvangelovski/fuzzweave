"""Acceleration options loaded only on use."""

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from typing import Any

from .core import Model, _number
from .symbolic import UNARY, Expr


def native(model: Model, rows: Sequence[tuple[float, float]]) -> list[float]:
    if len(model.axes) != 2:
        raise ValueError("two axes required")
    ext = import_module("fuzzweave_native")
    a, b = model.axes
    return list(ext.predict2(a.knots, b.knots, model.values, rows))


def compile_expression(tree: Expr) -> Callable[[Mapping[str, float]], float]:
    """Prebind each typed node to an operator closure, preserving lazy branches."""
    if tree.op == "var":
        return lambda x: _number(x[str(tree.value)])
    if tree.op == "const":
        value = tree.predict({})
        return lambda x: value
    children = tuple(map(compile_expression, tree.args))
    if tree.op == "if":
        return lambda x: children[1 if children[0](x) else 2](x)
    if tree.op in UNARY:
        fn = UNARY[tree.op]
        return lambda x: _number(fn(children[0](x)))

    def compute(x: Mapping[str, float]) -> float:
        a, b = children[0](x), children[1](x)
        if tree.op == "div":
            return _number(a / b) if abs(b) > 1e-12 else 1.0
        if tree.op == "lt":
            return float(a < b)
        return _number(
            a * b if tree.op == "mul" else a + b if tree.op == "add" else a - b
        )

    return compute


def population(model: Model, rows: Any, tables: Any, *, chunk: int = 64) -> Any:
    """Evaluate many candidate consequence vectors on one cached design."""
    import numpy as np

    from .batch import prepare

    plan = prepare(model, rows)
    z = np.asarray(tables, dtype=float)
    if (
        chunk < 1
        or z.ndim != 2
        or z.shape[1] != len(model.values)
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid tables or chunk size")
    out = np.zeros((len(z), plan._weight.shape[1]))
    for i in range(0, len(z), chunk):
        for ids, weights in zip(plan._index, plan._weight, strict=True):
            out[i : i + chunk] += z[i : i + chunk, ids] * weights
    return out


def native_linear(model: Model, rows: Sequence[float]) -> list[float]:
    if len(model.axes) != 1:
        raise ValueError("one axis required")
    ext = import_module("fuzzweave_native")
    return list(ext.predict1(model.axes[0].knots, model.values, rows))
