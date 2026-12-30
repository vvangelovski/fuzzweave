"""Regression tests for release-boundary behavior."""

import io
import sys
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fuzzweave import Axis, Constraints, Model, Search
from fuzzweave.cli import main
from fuzzweave.control import Scenario, tune
from fuzzweave.discovery import lexicase
from fuzzweave.environmental import _sms, _spea
from fuzzweave.experiments import trials
from fuzzweave.fast import native_linear
from fuzzweave.hybrid import reduce_type2
from fuzzweave.labs import lab
from fuzzweave.many import _niching, directions
from fuzzweave.pareto import Solution
from fuzzweave.portable import export
from fuzzweave.runtime import Release
from fuzzweave.symbolic import Expr

from .test_core import M


class Gates(TestCase):
    def test_cli_missing_parameters(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "model"
            for args in [("activate",), ("serve-once", "[]"), ("build",)]:
                file.write_text(
                    M.to_json()
                    if args[0] == "build"
                    else Release(M, Constraints(), (0, 15)).to_json()
                )
                with (
                    patch.object(sys, "argv", ["fw", args[0], str(file), *args[1:]]),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as err,
                ):
                    main()
                self.assertEqual(err.exception.code, 2)

    def test_invalid_resume(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "1.json").write_text('{"seed":2,"value":0}')
            with self.assertRaisesRegex(ValueError, "mismatch"):
                trials(root, [1], self.fail)

    def test_release_atomicity(self):
        release = Release(M, Constraints(), (0, 15))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "active"
            path.write_text("previous")
            with (
                patch.object(Release, "from_json", return_value=None),
                self.assertRaisesRegex(ValueError, "verification"),
            ):
                release.activate(path)
            self.assertEqual(path.read_text(), "previous")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_symbolic_domain(self):
        x = Expr("var", value="x")
        bad = Expr("log", (x,))
        rows = [{"x": -1.0}, {"x": -2.0}]
        with self.assertRaisesRegex(ValueError, "no valid tree"):
            lexicase([bad], rows, (1, 2), config=Search(1, 8, 1), affine=True)
        opts = [x] + [Expr("const", value=float(i)) for i in range(7)]
        fit = lexicase(
            opts, rows, (-1, -2), config=Search(2, 8, 10, patience=1), affine=True
        )
        self.assertEqual(fit.best, x)
        self.assertEqual(fit.evaluations, 16)

    def test_partial_fronts(self):
        refs = directions(2, 2)
        elite = Solution((), (0.0, 0.0))
        rest = [Solution((), (i, 4 - i)) for i in range(1, 4)]
        pool = [elite, *rest]
        for select in (_sms, _spea):
            self.assertEqual(select(pool, 1), [elite])
            self.assertIn(elite, select(pool, 2))
        self.assertEqual(_niching(pool, refs, 1, Random(1)), [elite])
        self.assertEqual(_niching(pool, refs, 4, Random(1)), pool)
        selected = _niching(pool, refs, 3, Random(1))
        self.assertEqual(len(selected), 3)
        self.assertIn(elite, selected)

    def test_limits(self):
        self.assertEqual(reduce_type2([(2, 0, 1), (3, 0, 1)]), (2, 3))
        with self.assertRaises(ValueError):
            native_linear(M, [0])
        axes = tuple(Axis(str(i), (0.0, 1.0), ("a", "b")) for i in range(13))
        with self.assertRaisesRegex(ValueError, "corners"):
            export(Model(axes, (0.0,) * 8192), target="c")

    def test_pid_baseline(self):
        cases = {
            name: (lab(name), Scenario(steps=6))
            for name in ("thermal", "manufacturing")
        }
        controller, result = tune(cases, Search(3, 8, 2))
        self.assertIsNone(controller.correction)
        self.assertEqual(result.evaluations, 16)

    @skipUnless(find_spec("numpy"), "optional arrays")
    def test_empty_data(self):
        import numpy as np

        from fuzzweave.batch import squared_error

        with self.assertRaisesRegex(ValueError, "empty training"):
            squared_error(M, np.empty((0, 2)), [])

    @skipUnless(find_spec("sklearn"), "optional estimator")
    def test_estimator_shape(self):
        from fuzzweave.sklearn import FuzzyRegressor

        model = FuzzyRegressor()
        with self.assertRaises(ValueError):
            model.fit([[0], [1]], [0, 1])
        model.fit([[0], [1], [2], [3]], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            model.predict([[1, 2]])
