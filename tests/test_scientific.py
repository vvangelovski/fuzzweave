from importlib.util import find_spec
from itertools import product
from random import Random
from unittest import TestCase, skipUnless

from fuzzweave import Axis, Model, Search
from fuzzweave.adaptive import adaptive
from fuzzweave.control import PID, Plant, Scenario, identify, plant, simulate, tune
from fuzzweave.design import d_optimal, experiment, informative, invariants, surrogate
from fuzzweave.fast import compile_expression, native, population
from fuzzweave.inference import (
    Premise,
    Sugeno,
    Term,
    induce,
    inspect_rules,
    mamdani,
    type2,
)
from fuzzweave.many import directions, many
from fuzzweave.pareto import Solution, dominates, fronts
from fuzzweave.portable import export
from fuzzweave.science import (
    KG,
    ONE,
    M,
    S,
    Unit,
    dimension,
    equations,
    library,
    sympy_cse,
)
from fuzzweave.symbolic import Expr, discover

from .test_core import M as TABLE

numpy = skipUnless(find_spec("numpy"), "NumPy required")
cfg = Search(27, 12, 12)


class Optimizers(TestCase):
    def check_method(self, method):
        trace = []

        def run():
            return adaptive(
                lambda x: sum((v - 0.23) ** 2 for v in x),
                [(-1, 1)] * 2,
                method=method,
                config=cfg,
                trace=trace,
            )

        r = run()
        self.assertEqual(r, run())
        self.assertEqual(r.evaluations, 144)
        self.assertEqual(len(trace), 22)
        self.assertLess(r.loss, 0.05)
        self.assertEqual(r.loss, min(r.history))
        self.assertEqual(r.loss, sum((v - 0.23) ** 2 for v in r.best))
        if method == "portfolio":
            self.assertEqual(len(set(trace)), 3)

    def test_de(self):
        self.check_method("jade")
        self.check_method("shade")
        self.assertEqual(
            adaptive(
                lambda x: 1.0, [(0, 1)], method="shade", config=Search(3, patience=1)
            ).evaluations,
            64,
        )
        with self.assertRaises(ValueError):
            adaptive(sum, [(0, 1)], method="bad", config=cfg)

    @numpy
    def test_cma(self):
        self.check_method("active")
        self.check_method("portfolio")
        adaptive(lambda x: 0.0, [(0, 1)], method="active", config=cfg)

    def test_fronts(self):
        rng = Random(32)
        for _ in range(100):
            rows = [
                Solution((i,), (rng.randrange(6), rng.randrange(5)), rng.randrange(3))
                for i in range(26)
            ]
            for front in fronts(rows):
                expected = [a for a in rows if not any(dominates(b, a) for b in rows)]
                self.assertEqual(front, tuple(expected))
                rows = [a for a in rows if a not in expected]
            self.assertFalse(rows)

    def test_many(self):
        refs = directions(3, 3)
        self.assertEqual(len(refs), 10)

        def f(x):
            return x[0], 1 - x[0], x[1]

        for m in ("moead", "nsga3"):
            out = many(
                f, [(0, 1)] * 2, method=m, config=Search(3, 10, 8), references=refs
            )
            self.assertTrue(out)
            self.assertEqual(fronts(out), (out,))
        with self.assertRaises(ValueError):
            directions(1, 2)
        with self.assertRaises(ValueError):
            many(f, [(0, 1)] * 2, method="moead", config=cfg, references=refs)
        with self.assertRaises(ValueError):
            many(
                lambda x: x,
                [(0, 1)] * 2,
                method="nsga3",
                config=Search(3, 10, 8),
                references=refs,
            )


class Inference(TestCase):
    def test_terms(self):
        with self.assertRaises(ValueError):
            Premise((None,))((float("nan"),))
        for name, p in [
            ("triangle", (0, 1, 2)),
            ("trapezoid", (0, 1, 2, 3)),
            ("gaussian", (1, 1)),
            ("bell", (1, 1, 2)),
        ]:
            term = Term(name, p)
            self.assertEqual(term(1), 1.0)
            self.assertLess(term(3), 1.0)
        self.assertEqual(Term("sigmoid", (0, 2))(0), 0.5)
        self.assertEqual(Term("sigmoid", (0, 2))(-1e5), 0)
        for name, p in [("triangle", (1, 0, 2)), ("bad", ()), ("bell", (0, 1, 0))]:
            with self.assertRaises(ValueError):
                Term(name, p)

    def test_mamdani(self):
        a = Term("triangle", (-1, 0, 1))
        rules = [(Premise((a, None), "min"), a)]
        for mode in ("mom", "centroid"):
            for op in ("product", "min"):
                self.assertAlmostEqual(
                    mamdani(
                        (0.2, 3),
                        rules,
                        (-1.0, -0.5, 0.0, 0.5, 1.0),
                        implication=op,
                        aggregation="prob_or",
                        defuzz=mode,
                    ),
                    0,
                )
        for grid in [(1, 0), (1, 2)]:
            with self.assertRaises(ValueError):
                mamdani((0, 0), rules, grid)
        with self.assertRaises(ValueError):
            mamdani((0, 0), rules, (-1.0, 0.0, 1.0), defuzz="bad")
        with self.assertRaises(ValueError):
            Premise(())

    def test_interval(self):
        def p(w):
            return Premise((Term("triangle", (-w, 1 - w, 2 - w)),))

        pairs = [(0.1, 0.5), (0.2, 0.9), (0.4, 0.6)]
        ys = [2, -1, 4]
        vals = [
            sum(x * y for x, y in zip(v, ys, strict=True)) / sum(v)
            for v in product(*pairs)
        ]
        lo, hi = type2(
            (0,), [(p(a), p(b), y) for (a, b), y in zip(pairs, ys, strict=True)]
        )
        self.assertAlmostEqual(min(vals), lo)
        self.assertAlmostEqual(max(vals), hi)
        with self.assertRaises(ValueError):
            type2((0,), [])
        with self.assertRaises(ValueError):
            type2((0,), [(p(0.8), p(0.2), 1.0)])

    def test_induction(self):
        t = Term("triangle", (0, 1, 2))
        rows = [(1.0,), (1.0,)]
        rules = induce([[t]], rows, (2.0, 4.0))
        p = Premise((t,))
        self.assertEqual(rules, ((p, 3.0),))
        report = inspect_rules([*rules, *rules, (p, 7.0)], [(0.0,), (1.0,)])
        self.assertEqual(report.conflicts, (p,))
        self.assertEqual(report.uncovered, (0,))
        self.assertEqual(len(report.rules), 2)
        with self.assertRaises(ValueError):
            induce([[t]], [(0.0,)], (2.0,))
        with self.assertRaises(ValueError):
            induce([], [], ())
        with self.assertRaises(ValueError):
            Sugeno((p,), (1.0,))
        with self.assertRaises(ValueError):
            Sugeno((p,), (1.0, 2.0))((4.0,))

    @numpy
    def test_linear(self):
        model = Sugeno.fit(
            [Premise((None,))], [(0.0,), (1.0,), (2.0,)], (1.0, 4.0, 7.0)
        )
        self.assertAlmostEqual(model((5.0,)), 16.0)
        with self.assertRaises(ValueError):
            Sugeno.fit([], [], ())


class Science(TestCase):
    def test_dimensions(self):
        x = Expr("var", value="x")
        y = Expr("var", value="y")
        units = {"x": M, "y": S}
        self.assertEqual(dimension(Expr("div", (x, y)), units), M / S)
        self.assertEqual(dimension(Expr("sqrt", (Expr("mul", (x, x)),)), units), M)
        self.assertEqual(dimension(Expr("const", value=1), units), ONE)
        self.assertEqual(dimension(Expr("lt", (x, x)), units), ONE)
        self.assertEqual(dimension(Expr("sin", (x,)), {"x": ONE}), ONE)
        for e in [Expr("add", (x, y)), Expr("exp", (x,)), Expr("sqrt", (y,))]:
            with self.assertRaises(ValueError):
                dimension(e, units)
        with self.assertRaises(ValueError):
            Unit((1,))
        with self.assertRaises(ValueError):
            library(units, M, 5)
        for t in library({"a": ONE, "b": ONE}, ONE):
            self.assertEqual(dimension(t, {"a": ONE, "b": ONE}), ONE)

    def test_compilation(self):
        x = Expr("var", value="x")
        y = Expr("const", value=2)
        for op in [
            "add",
            "sub",
            "mul",
            "div",
            "lt",
            "sin",
            "cos",
            "sqrt",
            "log",
            "exp",
            "if",
        ]:
            args = (
                (Expr("lt", (x, y)), x, y)
                if op == "if"
                else (x, y)
                if op in ("add", "sub", "mul", "div", "lt")
                else (x,)
            )
            e = Expr.from_json(Expr(op, args).to_json())
            self.assertTrue(e.formula())
            self.assertEqual(e.predict({"x": 1.0}), compile_expression(e)({"x": 1.0}))
        with self.assertRaises(ValueError):
            discover([{"x": 1}], [2], config=cfg, unary=["bad"])
        discover([{"x": -1}], [2], config=cfg, unary=["log", "sin"])

    @numpy
    def test_regression(self):
        rows = [{"m": i, "a": i + 1} for i in range(1, 6)]
        config = {
            "config": cfg,
            "units": {"m": KG, "a": M / S**2},
            "output": KG * M / S**2,
            "validation": [({"m": 6, "a": 7}, 105.0)],
        }
        out = equations(rows, tuple(2.5 * i * (i + 1) for i in range(1, 6)), **config)
        self.assertAlmostEqual(out[0].predict({"m": 6, "a": 7}), 105.0)
        with self.assertRaises(ValueError):
            equations(rows, (1.0,), **config)
        with self.assertRaises(ValueError):
            equations(
                [{"x": 1}],
                (1.0,),
                units={"x": S},
                output=M,
                config=cfg,
                validation=[({"x": 2}, 2.0)],
            )

    @skipUnless(find_spec("sympy"), "SymPy")
    def test_sympy(self):
        x = Expr("var", value="x")
        y = Expr("const", value=2)
        for op in ("add", "sub", "mul", "div", "lt", "sin", "if"):
            args = (
                (Expr("lt", (x, y)), x, y)
                if op == "if"
                else (x,)
                if op == "sin"
                else (x, y)
            )
            self.assertTrue(sympy_cse(Expr(op, args))[1])


class Control(TestCase):
    def test_plants(self):
        for name in [
            "motor",
            "spring",
            "pendulum",
            "thermal",
            "tanks",
            "battery",
            "hvac",
            "oscillator",
        ]:
            trace = simulate(
                plant(name), PID(1, 0, 0), Scenario(steps=12, delay=1, disturbance=0.1)
            )
            self.assertEqual(len(trace.commands), 12)
            self.assertGreaterEqual(trace.loss, 0)
        with self.assertRaises(ValueError):
            Scenario(delay=-2)
        with self.assertRaises(ValueError):
            plant("battery").step((0,), 1.0, 0.0)
        with self.assertRaises(ValueError):
            Plant((0,), lambda x, u: (), False).step((0,), 1.0, 1.0)

    def test_tuning(self):
        c = {"base": (plant("thermal"), Scenario(steps=10))}
        with self.assertRaises(ValueError):
            tune(c, cfg, fuzzy_only=True)
        for only in (True, False):
            p, r = tune(c, cfg, correction=TABLE, fuzzy_only=only)
            self.assertEqual(simulate(*[c["base"][0], p, c["base"][1]]).loss, r.loss)

    @numpy
    def test_identification(self):
        us = [1.0, 0.0, 1.0, 0.0, 1.0]
        ys = [0.0]
        for u in us:
            ys.append(plant("thermal").step((ys[-1],), u, 0.05)[0])
        tau, gain = identify(ys, us, 0.05)
        self.assertAlmostEqual(tau, 2.0, 6)
        self.assertAlmostEqual(gain, 1.0)
        with self.assertRaises(ValueError):
            identify([], [], 0.1)
        with self.assertRaises(ValueError):
            identify([0.0, 0.0, 0.0], [0.0, 0.0], 0.1)


class Discovery(TestCase):
    def test_experiment(self):
        study = experiment(
            [(1.0,), (2.0,), (3.0,)],
            [sum, lambda x: -sum(x), lambda x: 0.0],
            sum,
            budget=2,
            holdout=[((4.0,), 4.0)],
        )
        self.assertEqual(study.validation, 0)
        self.assertEqual(study.observed[0][0], (3.0,))
        with self.assertRaises(ValueError):
            experiment([(1.0,)], [], sum, budget=1, holdout=[((1.0,), 0.0)])
        with self.assertRaises(ValueError):
            informative([], [])
        self.assertEqual(
            invariants(sum, [(1.0,)], {"neg": lambda x: (-x[0],)}), {"neg": (1.0,)}
        )
        with self.assertRaises(ValueError):
            invariants(sum, [], {})

    @numpy
    def test_design(self):
        self.assertEqual(
            set(d_optimal([(1.0, -1.0), (1.0, 0.0), (1.0, 1.0)], 2)), {0, 2}
        )
        with self.assertRaises(ValueError):
            d_optimal([], 1)
        out = surrogate(lambda x: x[0] ** 2, [(-1.0, 1.0)], budget=7, seed=12)
        self.assertEqual(len(out), 7)
        with self.assertRaises(ValueError):
            surrogate(sum, [], budget=0, seed=0)
        with self.assertRaises(ValueError):
            surrogate(sum, [(0, 1)], budget=1, seed=0)

    @numpy
    def test_population(self):
        z = population(TABLE, [[1, 2.5]], [TABLE.values, (0.0,) * 6], chunk=1)
        self.assertEqual(z.tolist(), [[10.5], [0.0]])
        with self.assertRaises(ValueError):
            population(TABLE, [[1, 2]], [[1]])

    def test_export(self):
        for lang in ("c", "python", "rust"):
            self.assertTrue(export(TABLE, target=lang))
        with self.assertRaises(ValueError):
            export(TABLE, target="bad")
        close = Model((Axis("x", (1, 1 + 1e-10), ("a", "b")),), (1, 2))
        with self.assertRaises(ValueError):
            export(close, target="rust", precision=32)
        with self.assertRaises(ValueError):
            native(close, [])

    @skipUnless(find_spec("fuzzweave_native"), "Rust accelerator")
    def test_native(self):
        self.assertEqual(native(TABLE, [(1, 2.5)]), [10.5])
        with self.assertRaises(ValueError):
            native(TABLE, [(1, float("nan"))])
