from importlib.util import find_spec
from unittest import TestCase, skipUnless

from fuzzweave import Model

from .test_core import M, X, Y, Z


@skipUnless(find_spec("numpy"), "optional NumPy extra")
class Batch(TestCase):
    def test_scalar_agreement(self):
        import numpy as np

        from fuzzweave.batch import predict_many

        rng = np.random.default_rng(11)
        for axes in ((X,), (X, Y), (X, Y, Z)):
            m = Model(axes, tuple(range(3 * 2 ** (len(axes) - 1))))
            rows = rng.uniform(-3, 9, size=(500, len(axes)))
            np.testing.assert_allclose(
                predict_many(m, rows), [m(*r) for r in rows], atol=1e-12
            )
            self.assertEqual(predict_many(m, rows[:0]).shape, (0,))

    def test_reuse(self):
        from fuzzweave.batch import prepare

        rows = [[1.0, 2.5]]
        plan = prepare(M, rows)
        rows[0][0] = 0
        self.assertEqual(plan(M)[0], 10.5)
        self.assertEqual(plan(Model(M.axes, (7.0,) * 6))[0], 7.0)
        with self.assertRaises(ValueError):
            plan(Model((X,), (1, 2, 3)))

    def test_invalid(self):
        from fuzzweave.batch import prepare

        for rows in ([[1, 2, 3]], [[1, float("nan")]], [[1]], []):
            with self.assertRaises(ValueError):
                prepare(M, rows)
        with self.assertRaises(ValueError):
            prepare(M, [[1, 2]], max_entries=3)
        with self.assertRaises(TypeError):
            prepare(M, [["hi", "there"]])

    def test_regression(self):
        from fuzzweave import Search, fit
        from fuzzweave.batch import squared_error

        targets = [2.0, 3.0, 5.0]
        objective = squared_error(
            M, [[-1, 1], [0, 1], [2, 1]], targets, weights=[1.0, 2.0, 0.0]
        )
        targets[0] = 0.0
        self.assertAlmostEqual(objective(M), (4 + 18) / 3)
        result = fit(M, objective, bounds=(0.0, 15.0), config=Search(12))
        self.assertLess(result.loss, 0.02)

    def test_regression_validation(self):
        from fuzzweave.batch import squared_error

        for weights in ([0, 0], [1, -1], [1], [1, float("nan")]):
            with self.assertRaises(ValueError):
                squared_error(M, [[1, 2], [0, 2]], [2, 3], weights=weights)
