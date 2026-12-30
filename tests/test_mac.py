import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.mac_fronts import run, zdt1
from fuzzweave import Model, Search, hybrid
from fuzzweave.adaptive import adaptive
from fuzzweave.environmental import archive, optimize
from fuzzweave.experiments import trials
from fuzzweave.many import directions, layered, many, normalize
from fuzzweave.pareto import Solution, nsga2


class Mac(unittest.TestCase):
    def test_elite(self):
        calls = []

        def objective(x):
            calls.append(x)
            return (len(calls), len(calls))

        result = nsga2(objective, [(0, 1)], config=Search(1, 8, 5))
        self.assertEqual(result[0].point, calls[0])
        self.assertEqual(len(calls), 40)
        self.assertLess(run(zdt1, 0), 0.25)

    def test_fronts(self):
        refs = directions(2, 7)
        self.assertEqual(len(layered(3, 2, 1)), 9)
        self.assertEqual(normalize([Solution((), (1, 1))]), [(0, 0)])
        for method in ("spea2", "sms", "rvea", "nsga3", "moead"):
            calls = []

            def loss(x, calls=calls):
                calls.append(x)
                return x[0], 1 - x[0]

            solver = many if method in ("nsga3", "moead") else optimize

            def solve(solver=solver, method=method, loss=loss):
                return solver(
                    loss,
                    [(0, 1)],
                    config=Search(3, 8, 5),
                    method=method,
                    references=refs,
                )

            out = solve()
            self.assertEqual(out, solve())
            self.assertEqual(len(calls), 80)
            self.assertTrue(archive(out, 0.1))
            self.assertLessEqual(len(archive(out, 2)), 1)

    def test_shrink(self):
        for method in ("jso", "lshade", "de_portfolio"):
            calls = []

            def loss(x, calls=calls):
                calls.append(x)
                return sum(t * t for t in x)

            result = adaptive(
                loss, [(-2, 2)] * 3, method=method, config=Search(1, 13, 14)
            )
            self.assertEqual(result.evaluations, len(calls))
            self.assertEqual(len(calls), 182)
            self.assertEqual(result.loss, min(sum(t * t for t in x) for x in calls))
            self.assertEqual(sorted(result.history, reverse=True), list(result.history))

    def test_resume(self):
        with TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
            self.assertEqual(trials(Path(folder), [3, 2], abs, executor=pool), [3, 2])
            self.assertEqual(trials(Path(folder), [2, 3], self.fail), [2, 3])
            with self.assertRaises(ValueError):
                trials(Path(folder), [1, 1], abs)

    def test_fit(self):
        data = [(i / 10, i / 10) for i in range(11)]
        out = hybrid.train(data[::2], data[1::2], config=Search(2, 8, 3))
        self.assertLess(out.loss, 0.01)
        self.assertEqual(Model.from_json(out.best.to_json()), out.best)

    def test_explain(self):
        m = hybrid.table((0.0, 1.0, 2.0), (0.0, 2.0, 0.0))
        self.assertEqual(hybrid.envelope(m, [None]), (0, 2))
        self.assertEqual(hybrid.audit(m, [(0.5,)])["sampled_range"], (1, 1))
        self.assertEqual(hybrid.counterfactual(m, (1.8,), 1), (1.5,))
        self.assertIsNone(hybrid.counterfactual(m, (0.0,), 3))
        self.assertEqual(hybrid.reduce_type2([(0, 0.5, 1), (3, 0.5, 1)]), (1, 2))
        self.assertEqual(hybrid.calibrate((1, 3, 2), 0.25), 3)

    def test_distances(self):
        from fuzzweave.pareto import area, crowding, fronts

        items = tuple(
            Solution((), x) for x in [(1.0, 5.0), (2.0, 3.0), (4.0, 2.0), (5.0, 1.0)]
        )
        self.assertEqual(area(items, (6.0, 6.0)), 16.0)
        self.assertEqual(crowding(items), (float("inf"), 1.5, 1.25, float("inf")))
        self.assertEqual(fronts(items + (Solution((), (5.0, 5.0)),))[0], items)

    def test_operators(self):
        from random import Random

        from fuzzweave.pareto import _mutate, _sbx

        rng = Random(3)
        for x in (0.0, 0.1, 0.5, 0.9, 1.0):
            for _ in range(40):
                self.assertTrue(0 <= _sbx(x, 1 - x, rng) <= 1)
                self.assertTrue(0 <= _mutate(x, rng) <= 1)
        self.assertAlmostEqual(
            _mutate(0.25, Random(1)),
            0.25
            + (2 * Random(1).random() + (1 - 2 * Random(1).random()) * 0.75**21)
            ** (1 / 21)
            - 1,
        )
        self.assertAlmostEqual(
            _mutate(0.75, Random(2)),
            1.75
            - (2 * (1 - Random(2).random()) + (2 * Random(2).random() - 1) * 0.75**21)
            ** (1 / 21),
        )

    def test_calibration(self):
        m = hybrid.table((-2.0, 0.0, 3.0), (-1.0, 1.0, 4.0))
        self.assertEqual(hybrid.counterfactual(m, (-1.0,), 2.0), (1.0,))
        self.assertEqual(hybrid.counterfactual(m, (-1.0,), -1.0), (-1.0,))
        self.assertEqual(hybrid.envelope(m, [0.5]), (1.5, 1.5))
        self.assertEqual(hybrid.audit(m, [])["guaranteed_nondecreasing"], ("x",))
        self.assertEqual(hybrid.calibrate((1.0,), 0.05), float("inf"))
        with self.assertRaises(ValueError):
            hybrid.reduce_type2([(1, 0, 0)])
