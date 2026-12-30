"""Independent fuzzy numeric reference."""

import json
import random

import numpy as np
import skfuzzy as fuzz

from fuzzweave.inference import Premise, Term, mamdani

if __name__ == "__main__":
    grid = np.linspace(-2, 2, 301)
    errors = {}
    for name, params, reference in [
        ("triangle", (-1.0, 0.0, 1.0), fuzz.trimf(grid, [-1, 0, 1])),
        ("trapezoid", (-1.0, -0.4, 0.4, 1.0), fuzz.trapmf(grid, [-1, -0.4, 0.4, 1])),
        ("gaussian", (0.1, 0.5), fuzz.gaussmf(grid, 0.1, 0.5)),
        ("sigmoid", (0.2, 3.0), fuzz.sigmf(grid, 0.2, 3.0)),
        ("bell", (0.2, 0.4, 2.0), fuzz.gbellmf(grid, 0.4, 2.0, 0.2)),
    ]:
        term = Term(name, params)
        errors[name] = float(
            max(abs(reference - np.array([term(float(x)) for x in grid])))
        )
    errors["centroid"] = 0.0
    rng = random.Random(33)
    terms = [Term("gaussian", (x, 0.6)) for x in (-1.0, 1.0)]
    rules = [(Premise((a,)), b) for a, b in zip(terms, reversed(terms), strict=True)]
    for _ in range(200):
        x = rng.uniform(-2.0, 2.0)
        v = mamdani((x,), rules, tuple(map(float, grid)))
        y = fuzz.defuzz(
            grid,
            np.maximum.reduce(
                [
                    np.minimum(fuzz.gaussmf(x, mu, 0.6), fuzz.gaussmf(grid, -mu, 0.6))
                    for mu in (-1.0, 1.0)
                ]
            ),
            "centroid",
        )
        errors["centroid"] = max(errors["centroid"], float(abs(v - y)))
    if max(errors.values()) > 1e-12:
        raise AssertionError(errors)
    print(json.dumps(errors))
