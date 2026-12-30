"""Regression tests for malformed policies and impossible budgets."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase

from fuzzweave import Rule, Search, envelope
from fuzzweave.audit import counterexample, paired_interval, propagate, refine
from fuzzweave.pareto import nsga2
from fuzzweave.runs import publish_batch, run_shard, split
from fuzzweave.runtime import Release
from fuzzweave.sparse import Hierarchy, Sparse, prune
from fuzzweave.symbolic import Expr, discover

from .test_core import M, X


class Rejection(TestCase):
    def test_budgets(self):
        with self.assertRaises(ValueError):
            nsga2(lambda x: x, [(0, 1)], config=Search(1, patience=3))
        with self.assertRaises(ValueError):
            counterexample(M, {}, (1.0, 0.0))
        with self.assertRaises(ValueError):
            propagate(M, {"x": 1}, {"x": -1})
        with self.assertRaises(ValueError):
            paired_interval([], [], seed=1)
        with self.assertRaises(ValueError):
            refine(len, lambda n: None, rounds=-1)
        with self.assertRaises(ValueError):
            envelope(M, {}, max_points=0)
        with self.assertRaises(ValueError):
            split([], 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "batch"
            publish_batch(path, [(1.0,)], 1)
            with self.assertRaises(ValueError):
                run_shard(path, 1, sum)

    def test_sparse(self):
        with self.assertRaises(ValueError):
            Sparse((), (), 1)
        with self.assertRaises(ValueError):
            Sparse((X,), (Rule(("invalid",), 1.0),), 0)
        with self.assertRaises(ValueError):
            Sparse((X,), (), 1.0).predict({})
        with self.assertRaises(ValueError):
            prune(M, lambda m: 1.0, penalty=-1, fallback=0, config=Search(0))
        with self.assertRaises(ValueError):
            Hierarchy((), ())
        with self.assertRaises(ValueError):
            Hierarchy(("x", "y"), (("answer", M),)).predict({})
        with self.assertRaises(ValueError):
            Hierarchy.from_json('["wrong", [], []]')
        with self.assertRaises(TypeError):
            Hierarchy.from_json('["hierarchy/1", [], [["x", 1]]]')
        with self.assertRaises(ValueError):
            Release.from_json("{}")

    def test_expressions(self):
        with self.assertRaises(TypeError):
            Expr("var", value=2)
        with self.assertRaises(TypeError):
            Expr("const", value="x")
        x = Expr("var", value="x")
        c = Expr("const", value=0.0)
        with self.assertRaises(ValueError):
            Expr("add", (x, x), value=2)
        with self.assertRaises(ValueError):
            Expr.from_json('["expr/1",[]]')
        condition = Expr("lt", (x, c))
        self.assertEqual(Expr("if", (condition, x, x)).simplify(), x)
        self.assertEqual(Expr("add", (x, c)).simplify(), x)
        self.assertIn("protected_div", Expr("div", (x, c)).formula())
        tree = ["var", "x", []]
        for _ in range(35):
            tree = ["mul", None, [tree, ["const", 1.0, []]]]
        with self.assertRaises(ValueError):
            Expr.from_json(json.dumps(["expr/1", tree]))
        with self.assertRaises(ValueError):
            discover([], [], config=Search(1))
        with self.assertRaises(ValueError):
            discover([{"x": 1}], [1], config=Search(0), initial=[condition])
