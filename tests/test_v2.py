import json
import math
import random
import runpy
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from fuzzweave import Axis, Constraints, Model, Search
from fuzzweave.audit import (
    adversary,
    counterexample,
    paired_interval,
    propagate,
    slopes,
)
from fuzzweave.pareto import Solution, area, crowding, dominates, fronts, nsga2
from fuzzweave.runs import Journal, gather, split, worker
from fuzzweave.runtime import Release, export_python
from fuzzweave.sparse import Hierarchy, Sparse, prune
from fuzzweave.strategies import optimize
from fuzzweave.symbolic import Expr, discover

from .test_core import M, X, Y, Z


def loss(x):
    return sum((v - 0.2) ** 2 for v in x)


class Strategies(TestCase):
    def run_strategy(self, method):
        cfg = Search(3, 32, 50)
        args = {"method": method, "config": cfg}
        r = optimize(loss, [(-1, 1)] * 3, **args)
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(r, optimize(loss, [(-1, 1)] * 3, executor=pool, **args))
        self.assertLess(r.loss, 0.03)
        self.assertEqual(r.evaluations, 1600)
        self.assertEqual(loss(r.best), r.loss)
        self.assertEqual(tuple(sorted(r.history, reverse=True)), r.history)

    def test_ep(self):
        self.run_strategy("ep")

    def test_de(self):
        self.run_strategy("de")

    def test_random(self):
        self.run_strategy("random")

    @skipUnless(find_spec("numpy"), "optional CMA")
    def test_cma(self):
        self.run_strategy("cma")

    def test_patience(self):
        for method in ("ep", "de", "random"):
            r = optimize(
                lambda x: 1.0, [(0.0, 1.0)], method=method, config=Search(1, patience=2)
            )
            self.assertEqual(r.evaluations, 96)

    def test_bad_method_and_bounds(self):
        for method, bounds in [("bad", [(0, 1)]), ("de", []), ("ep", [(1, 0)])]:
            with self.assertRaises(ValueError):
                optimize(loss, bounds, method=method, config=Search(1))


class Many(TestCase):
    def test_dominance(self):
        a, b, c, d = [Solution((), p) for p in [(1, 3), (2, 2), (3, 1), (3, 3)]]
        f = Solution((), (0, 0), 0.1)
        self.assertTrue(dominates(a, f))
        self.assertEqual(fronts([a, b, c, d, f]), ((a, b, c), (d,), (f,)))
        self.assertEqual(crowding((a, b, c)), (math.inf, 2.0, math.inf))
        self.assertEqual(area([a, b, c, d, f], (4, 4)), 6.0)
        with self.assertRaises(ValueError):
            dominates(a, Solution((), (1.0,)))
        with self.assertRaises(ValueError):
            Solution((), (), 0)
        with self.assertRaises(ValueError):
            Solution((), (1,), -1)

    def test_constrained(self):
        def obj(x):
            return x[0], 1 - x[0]

        cfg = Search(4, 24, 10)
        pop = nsga2(obj, [(0, 1)], config=cfg, constraints=[lambda x: x[0] - 0.5])
        self.assertGreater(len(pop), 8)
        self.assertTrue(all(p.point[0] <= 0.5 for p in pop))
        self.assertEqual(fronts(pop), (pop,))
        self.assertGreater(area(pop, (1, 1)), 0.3)

    def test_infeasible(self):
        pop = nsga2(
            lambda x: (1.0, 2.0),
            [(0, 1)],
            config=Search(3, 12, 4),
            constraints=[lambda x: 1 + x[0]],
        )
        self.assertTrue(all(p.violation > 0 for p in pop))
        self.assertEqual(area(pop, (2, 3)), 0.0)

    def test_constant(self):
        p = Solution((), (2.0, 2.0))
        self.assertEqual(crowding((p, p)), (0.0, 0.0))
        self.assertEqual(fronts([]), ())


class Structure(TestCase):
    def test_sparse_roundtrip(self):
        m = Sparse(M.axes, M.rules, 77)
        self.assertEqual(Sparse.from_json(m.to_json()), m)
        self.assertAlmostEqual(m.predict({"x": 1, "y": 3}), M(1, 3))
        m = Sparse(M.axes, M.rules[1:], 77)
        self.assertEqual(m.explain({"x": -1, "y": 1}).matches, ())
        self.assertEqual(m.predict({"x": -1, "y": 1}), 77)
        self.assertEqual(m.predict({"x": -1, "y": 2}), 3.0)

    def test_prune(self):
        result = prune(
            M,
            lambda m: abs(m.predict({"x": 2, "y": 4}) - 15),
            penalty=0.01,
            fallback=0,
            config=Search(5),
        )
        self.assertEqual(result.best.rules, (M.rules[-1],))

    def test_hierarchy(self):
        m = Model((Axis("first", (0.0, 15.0), ("min", "max")),), (0.0, 1.0))
        h = Hierarchy(("x", "y"), (("first", M), ("second", m)))
        self.assertEqual(h.predict({"x": 2, "y": 4}), 1)
        with self.assertRaises(ValueError):
            Hierarchy(("x",), (("first", m),))
        with self.assertRaises(ValueError):
            Sparse(M.axes, M.rules * 2, 0)
        with self.assertRaises(ValueError):
            Sparse.from_json("{}")


class Programs(TestCase):
    def test_typecheck(self):
        x = Expr("var", value="x")
        zero = Expr("const", value=0)
        cond = Expr("lt", (x, zero))
        for op, args in [
            ("bad", ()),
            ("add", (x, cond)),
            ("if", (x, x, x)),
            ("var", (zero,)),
        ]:
            with self.assertRaises(ValueError):
                Expr(op, args)
        node = Expr("if", (cond, zero, x))
        self.assertEqual(node.predict({"x": -4}), 0)
        self.assertEqual(node.predict({"x": 5}), 5)
        self.assertEqual(Expr.from_json(node.to_json()), node)
        self.assertEqual(Expr("div", (x, zero)).predict({"x": 42}), 1.0)
        self.assertIn("if", node.formula())

    def test_simplify(self):
        x = Expr("var", value="x")
        one = Expr("const", value=1)
        self.assertEqual(Expr("mul", (x, one)).simplify(), x)
        self.assertEqual(Expr("add", (one, one)).simplify(), Expr("const", value=2))

    def test_discovery(self):
        rows = [{"x": i} for i in range(-5, 6)]
        result = discover(
            rows, [i * i + 2 for i in range(-5, 6)], config=Search(2, 64, 50)
        )
        self.assertLessEqual(result.best.depth, 5)
        for x in [12, -9, 1.25]:
            self.assertEqual(result.best.predict({"x": x}), x * x + 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            discover([{"x": 1}, {"z": 1}], [1, 2], config=Search(2))
        with self.assertRaises(ValueError):
            Expr.from_json('["expr/2", []]')


class Safety(TestCase):
    def test_witness(self):
        box = {"x": (-1, 2), "y": (1, 4)}
        witness = counterexample(M, box, (0, 10))
        self.assertEqual(witness.excess, 5)
        self.assertEqual(M.predict(dict(witness.point.inputs)), 15)
        self.assertIsNone(counterexample(M, box, (0, 15)))
        self.assertEqual(slopes(M), {"x": 6.0, "y": 1.0})
        self.assertEqual(propagate(M, {"x": 0, "y": 1}, {"x": 1, "y": 0}), (0.0, 9.0))

    def test_stochastic(self):
        r = adversary(lambda p: p["v"] - 0.8, {"v": (0, 1)}, config=Search(8))
        self.assertGreater(r.excess, 0.19)
        self.assertIsNone(adversary(lambda p: -1, {"v": (0, 1)}, config=Search(8)))

    def test_pairs(self):
        self.assertEqual(paired_interval([1, 2], [0, 1], seed=3), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            paired_interval([2], [], seed=1)


class Deployment(TestCase):
    def test_export(self):
        rng = random.Random(8)
        with TemporaryDirectory() as d:
            dest = Path(d) / "model.py"
            for axes in [(X,), (X, Y), (X, Y, Z)]:
                m = Model(
                    axes,
                    tuple(
                        rng.random()
                        for _ in range(math.prod(len(a.knots) for a in axes))
                    ),
                )
                dest.write_text(export_python(m))
                predict = runpy.run_path(str(dest))["predict"]
                for _ in range(100):
                    inputs = {a.name: rng.uniform(-4, 9) for a in axes}
                    self.assertAlmostEqual(predict(inputs), m.predict(inputs))
                with self.assertRaises(ValueError):
                    predict({})

    def test_release(self):
        r = Release(M, Constraints((("x", 1),), (("y", 3.0),)), (0.0, 15.0))
        with TemporaryDirectory() as d:
            path = Path(d) / "release.json"
            r.activate(path)
            self.assertEqual(Release.from_json(path.read_text()), r)
        obj = json.loads(r.to_json())
        obj["model"]["values"][0] = 8.0
        with self.assertRaises(ValueError):
            Release.from_json(json.dumps(obj))
        with self.assertRaises(ValueError):
            Release(M, Constraints(), (0, 14))

    def test_scatter(self):
        points = [(1.0,), (3.0,), (4.0,)]
        shards = split(points, 2)
        replies = [worker(s, loss) for s in shards]
        self.assertEqual(gather(points, reversed(replies)), tuple(map(loss, points)))
        for invalid in [replies[:1], replies * 2, ["[[0,[4],0]]"]]:
            with self.assertRaises(ValueError):
                gather(points, invalid)

    def test_journal(self):
        with TemporaryDirectory() as d:
            log = Journal(Path(d) / "runs.db")
            log.save("test", {"seed": 1})
            self.assertEqual(log.load("test"), {"seed": 1})
            self.assertEqual(log.names(), ("test",))
            with self.assertRaises(sqlite3.IntegrityError):
                log.save("test", {})
            with self.assertRaises(KeyError):
                log.load("missing")
