import unittest
from importlib.util import find_spec
from math import exp
from random import Random

from fuzzweave import Search, hybrid
from fuzzweave.control import PID, Scenario, plant, simulate
from fuzzweave.discovery import (
    conservation,
    cross,
    discriminate,
    lexicase,
    symmetry,
    trajectory,
)
from fuzzweave.fast import native_linear
from fuzzweave.hybrid import table
from fuzzweave.labs import chronological, compare, twin
from fuzzweave.spaces import Parameter, decode, restart
from fuzzweave.symbolic import Expr


class Labs(unittest.TestCase):
    def test_restarts(self):
        for mode in ("ipop", "bipop"):
            calls = []

            def f(x, calls=calls):
                calls.append(x)
                return 1.0

            result = restart(
                f,
                [(-1, 1)] * 2,
                config=Search(1, 12, 20),
                mode=mode,
                repeats=3,
                stagnation=1,
            )
            self.assertEqual(len(calls), 240)
            self.assertEqual(result.evaluations, 240)
            self.assertGreater(len(result.history), 2)
            self.assertTrue(all(-1 <= x <= 1 for row in calls for x in row))
        result = restart(lambda x: x[0] ** 2, [(-1, 1)], config=Search(1, 12, 20))
        self.assertLess(result.loss, 0.0001)

    def test_space(self):
        params = [
            Parameter("kind", ("a", "b")),
            Parameter("n", range(1, 6), ("kind", "a")),
            Parameter("rate", (1.0, 3.0)),
        ]
        self.assertEqual(
            decode(params, (0, 1, 0.5)), {"kind": "a", "n": 5, "rate": 2.0}
        )
        self.assertEqual(
            decode(params, (1, 1, 1), lambda d: {**d, "rate": 2.0}),
            {"kind": "b", "rate": 2.0},
        )

    def test_physics(self):
        x = Expr("var", value="x")
        neg = Expr("mul", (Expr("const", value=-1.0), x))
        self.assertLess(
            trajectory(neg, tuple(exp(-i / 10) for i in range(10)), 0.1), 1e-11
        )
        self.assertEqual(symmetry(x, {"x": 2}, "x", odd=True), 0)
        self.assertEqual(conservation((2, -1), (1, 2)), 0)
        self.assertLessEqual(cross(x, neg, Random(1), 1).size, 1)
        result = lexicase(
            [neg, x],
            [{"x": 1}, {"x": 2}],
            (-1, -2),
            config=Search(0, 8, 4),
            physical=lambda p: symmetry(p, {"x": 1}, "x", odd=True),
        )
        self.assertEqual(result.best, neg)
        self.assertEqual(result.evaluations, 32)

    def test_experiments(self):
        observations, probs = discriminate(
            {(1.0,): 1.0, (2.0,): 2.0, (5.0,): 10.0},
            [lambda x: x[0], lambda x: -x[0]],
            lambda x: x[0],
            3.0,
        )
        self.assertEqual(observations, [((2.0,), 2.0), ((1.0,), 1.0)])
        self.assertGreater(probs[0], 0.99)

    def test_control(self):
        case = Scenario(steps=3)
        y = simulate(
            plant("thermal"), PID(1, 0, 0), case, intervals=(0.1, 0.2, 0.3), bias=0.1
        )
        self.assertAlmostEqual(y.commands[0], 0.9)
        self.assertAlmostEqual(
            y.iae,
            sum((1 - v) * dt for v, dt in zip(y.outputs, (0.1, 0.2, 0.3), strict=True)),
        )
        with self.assertRaises(ValueError):
            simulate(plant("thermal"), PID(1, 0, 0), case, intervals=(0.1,))
        self.assertEqual(len(compare("microgrid", [0.2])), 5)
        self.assertAlmostEqual(
            twin((0.0, 1.0, 0.5), (1.0, 0.0)).step((1.0,), 1.0, 1.0)[0], 1.5
        )
        self.assertEqual(chronological((1, 2, 4, 5), 2)[2], 3.0)

    @unittest.skipUnless(find_spec("sklearn"), "optional sklearn")
    def test_estimator(self):
        from sklearn.base import clone

        from fuzzweave.sklearn import FuzzyRegressor

        m = clone(FuzzyRegressor()).fit([[i] for i in range(12)], list(range(12)))
        self.assertEqual(m.predict([[1], [2]]).shape, (2,))

    @unittest.skipUnless(find_spec("fuzzweave_native"), "optional Rust extension")
    def test_native(self):
        m = table((0.0, 1.0, 3.0), (2.0, 0.0, 1.0))
        rows = [-1.0, 0.5, 1.0, 2.0, 4.0]
        self.assertEqual(native_linear(m, rows), [m(x) for x in rows])

    def test_affine(self):
        x = Expr("var", value="x")
        model = lexicase(
            [x], [{"x": 1}, {"x": 2}], (5, 8), affine=True, config=Search(0, 8, 2)
        )
        self.assertAlmostEqual(model.best.predict({"x": 3}), 11)
        self.assertLessEqual(model.best.size, 31)

    def test_validation(self):
        from fuzzweave.environmental import archive, optimize
        from fuzzweave.labs import lab

        for action in (
            lambda: lab("unknown"),
            lambda: chronological((1.0,), 0),
            lambda: twin((1.0, 1.0, 1.0), (1.0, 1.0)),
            lambda: twin((1.0,), (1.0,)),
            lambda: decode([Parameter("x", range(2), ("y", 1))], (0.0,)),
            lambda: decode([Parameter("x", range(2))], (2.0,)),
            lambda: restart(sum, [(0.0, 1.0)], config=Search(1, 8, 1), repeats=3),
            lambda: restart(sum, [(0.0, 1.0)], config=Search(1), mode="unknown"),
            lambda: lexicase([], [], (), config=Search(0)),
            lambda: trajectory(Expr("var", value="x"), (), 1),
            lambda: discriminate({}, [], sum, 0),
            lambda: archive([], 0),
            lambda: optimize(tuple, [(0, 1)], config=Search(0), method="sms"),
            lambda: optimize(tuple, [(0, 1)], config=Search(0), method="rvea"),
            lambda: optimize(tuple, [(0, 1)], config=Search(0), method="bad"),
            lambda: hybrid.calibrate((), 1),
            lambda: hybrid.train([], [], config=Search(0)),
        ):
            with self.assertRaises(ValueError):
                action()
