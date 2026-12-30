"""Generate diverse tables and check their structural guarantees without dependencies."""

import argparse
import json
from itertools import product
from math import isclose, prod
from random import Random

from fuzzweave import Axis, Constraints, Model, envelope


def run(count):
    rng = Random(9929)
    for i in range(count):
        d = rng.randint(1, 4)
        sizes = [rng.randint(2, 4) for _ in range(d)]
        axes = tuple(
            Axis(str(j), tuple(range(k)), tuple(map(str, range(k))))
            for j, k in enumerate(sizes)
        )
        base = Model(axes, tuple(rng.uniform(-10.0, 10.0) for _ in range(prod(sizes))))
        directions = tuple(
            (a.name, rng.choice((-1, 1))) for a in axes if rng.random() < 0.8
        )
        caps = tuple((a.name, rng.uniform(0.0, 8.0)) for a in axes)
        c = Constraints(directions, caps)
        model = Model.from_json(c.apply(base).to_json())
        c.check(model)
        points = list(product(*(a.knots for a in axes)))
        table = {x: model(*x) for x in points}
        if list(table.values()) != list(model.values):
            raise AssertionError("wrong grid order")
        for j, axis in enumerate(axes):
            groups = {}
            for x, v in table.items():
                groups.setdefault(x[:j] + x[j + 1 :], []).append(v)
            peak = max(max(v) - min(v) for v in groups.values())
            if peak > caps[j][1] + 1e-12 or not isclose(
                peak, model.influence(axis.name), abs_tol=1e-12
            ):
                raise AssertionError(i)
            if axis.name in dict(directions):
                reverse = dict(directions)[axis.name] < 0
                if any(sorted(v, reverse=reverse) != v for v in groups.values()):
                    raise AssertionError("direction")
        box = {
            a.name: tuple(sorted([rng.uniform(-1, k), rng.uniform(-1, k)]))
            for a, k in zip(axes, sizes, strict=True)
        }
        bounds = envelope(model, box)
        for _ in range(3):
            x = {k: rng.uniform(*v) for k, v in box.items()}
            y = model.predict(x)
            if not bounds.minimum.output - 1e-12 <= y <= bounds.maximum.output + 1e-12:
                raise AssertionError("envelope")
            trace = model.explain(x)
            if not isclose(
                sum(m.contribution for m in trace.matches), y, abs_tol=1e-12
            ):
                raise AssertionError("explanation")
    return {
        "tables": count,
        "seed": 9929,
        "inputs_per_table": 3,
        "dimensions": [1, 4],
        "labels_per_axis": [2, 4],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=1000)
    print(json.dumps(run(p.parse_args().count)))
