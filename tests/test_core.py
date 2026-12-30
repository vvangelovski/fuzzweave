import json
import math
import random
from dataclasses import FrozenInstanceError
from itertools import product
from unittest import TestCase

from fuzzweave import Axis, Constraints, Model, Rule, envelope

X = Axis("x", (-1.0, 0.0, 2.0), ("a", "b", "c"))
Y = Axis("y", (1.0, 4.0), ("L", "H"))
Z = Axis("z", (5.0, 7.0), ("cold", "hot"))
M = Model((X, Y), (0.0, 3.0, 6.0, 9.0, 12.0, 15.0))


class Rules(TestCase):
    def test_mutable_sources_are_copied(self):
        labels = ["a", "b"]
        knots = [1, 3]
        axis = Axis("k", knots, labels)
        row = Rule(labels, 2)
        values = [1, 2]
        m = Model([axis], values)
        cache = {m: 1}
        labels.clear()
        knots.clear()
        values.clear()
        self.assertEqual(row.when, ("a", "b"))
        self.assertEqual(cache[m], 1)
        self.assertEqual(m(2), 1.5)
        for obj, attr in [(row, "value"), (m, "values"), (axis, "labels")]:
            with self.assertRaises(FrozenInstanceError):
                setattr(obj, attr, 5)

    def test_bad_axis(self):
        for name, keys, labels in [
            (" ", (0, 1), ("a", "b")),
            ("q", (1,), ("a",)),
            ("q", (1, 1), ("a", "b")),
            ("q", (1, 0), ("a", "b")),
            ("q", (0, 1), ("a", "a")),
            ("q", (1, 2), ("a",)),
            ("q", (0, math.nan), ("a", "b")),
            ("q", (-1e308, 1e308), ("a", "b")),
        ]:
            with self.assertRaises(ValueError):
                Axis(name, keys, labels)

    def test_bad_rules(self):
        with self.assertRaises(ValueError):
            Rule((), 2)
        with self.assertRaises(ValueError):
            Model.from_rules((X, Y), M.rules[:-1])
        with self.assertRaises(ValueError):
            Model.from_rules((X, Y), M.rules + (M.rules[0],))
        with self.assertRaises(ValueError):
            Model.from_rules((X, Y), M.rules[:-1] + (Rule(("d", "H"), 0),))
        with self.assertRaises(ValueError):
            Model((X, X), tuple(range(9)))
        with self.assertRaises(ValueError):
            Model((X,), ())
        with self.assertRaises(ValueError):
            Model((), (1.0,))
        with self.assertRaises(TypeError):
            Rule("ab", 1)

    def test_order(self):
        self.assertEqual(Model.from_rules((X, Y), reversed(M.rules)), M)
        self.assertEqual(M.predict({"y": 2.5, "x": 1}), 10.5)
        self.assertEqual(M(-20, 400), 3)
        self.assertEqual(M(2, -1), 12)

    def test_labels(self):
        self.assertEqual(X.memberships(-0.25), (("a", 0.25), ("b", 0.75)))
        self.assertEqual(X.memberships(0), (("b", 1.0),))
        self.assertEqual(X.memberships(100), (("c", 1.0),))

    def test_inputs(self):
        for xs in [(), (1,), (1, 2, 3), (math.nan, 2), (1, math.inf)]:
            with self.assertRaises(ValueError):
                M(*xs)
        for inputs in ({"a": 1, "b": 2}, {"x": 1}, {"x": 2, "y": 1, "z": 0}):
            with self.assertRaises(ValueError):
                M.predict(inputs)
        for x in ("1", True, None, 1j):
            with self.assertRaises(TypeError):
                M(x, 1)

    def test_random_against_dense_reference(self):
        rng = random.Random(9)
        for dimensions in range(1, 6):
            axes = tuple(
                Axis(f"a{i}", (-1.0, 0.0, 2.0), ("a", "b", "c"))
                for i in range(dimensions)
            )
            m = Model(axes, tuple(rng.uniform(-10, 10) for _ in range(3**dimensions)))
            rules = m.rules
            for _ in range(50):
                xs = [rng.uniform(-2, 3) for a in axes]
                memberships = [
                    dict(a.memberships(x)) for a, x in zip(axes, xs, strict=True)
                ]
                expected = sum(
                    rule.value
                    * math.prod(
                        d.get(label, 0)
                        for d, label in zip(memberships, rule.when, strict=True)
                    )
                    for rule in rules
                )
                trace = m.explain({a.name: x for a, x in zip(axes, xs, strict=True)})
                self.assertAlmostEqual(sum(t.weight for t in trace.matches), 1)
                self.assertLessEqual(len(trace.matches), 2**dimensions)
                self.assertAlmostEqual(
                    sum(t.contribution for t in trace.matches), expected
                )
                self.assertAlmostEqual(trace.output, expected)

    def test_round_trip(self):
        self.assertEqual(Model.from_json(M.to_json()), M)
        self.assertEqual(Model.from_json(M.to_json()).to_json(), M.to_json())
        m = Model((Axis("влага", (0, 1), ("суво", "мокро")),), (1.0, 0.0))
        self.assertEqual(Model.from_json(m.to_json()), m)

    def test_invalid_json(self):
        for text in (
            "{}",
            "[]",
            "null",
            "{",
            '{"a":0,"a":1}',
            M.to_json().replace("/1", "/2"),
            M.to_json().replace("0.0", "NaN"),
            M.to_json().replace("0.0", "1e999"),
        ):
            with self.assertRaises(ValueError):
                Model.from_json(text)
        for field in ("values", "axes", "other"):
            obj = json.loads(M.to_json())
            obj[field] = {}
            with self.assertRaises((TypeError, ValueError)):
                Model.from_json(json.dumps(obj))
        obj = json.loads(M.to_json())
        obj["axes"][0]["labels"] = "abc"
        with self.assertRaises(ValueError):
            Model.from_json(json.dumps(obj))


class Sensitivity(TestCase):
    def test_monotonicity(self):
        self.assertTrue(M.monotone("y"))
        self.assertFalse(M.monotone("y", increasing=False))
        self.assertEqual(M.influence("x"), 12.0)
        self.assertEqual(M.influence("y"), 3.0)
        with self.assertRaises(ValueError):
            M.influence("none")

    def test_cap_all_axes(self):
        rng = random.Random(11)
        for _ in range(100):
            m = Model((X, Y, Z), tuple(rng.uniform(-20, 20) for _ in range(12)))
            constraints = Constraints(
                (("x", 1), ("y", -1)), (("x", 3.0), ("y", 2.0), ("z", 1.0))
            )
            limited = constraints.apply(m)
            constraints.check(Model.from_json(limited.to_json()))
            self.assertLessEqual(limited.influence("z"), 1 + 1e-12)
            self.assertEqual(m.limit("z", 0).influence("z"), 0.0)
            self.assertAlmostEqual(limited(-1, 1, 5), m(-1, 1, 5))

    def test_cap_nonmonotone(self):
        m = Model((X,), (0.0, 2.0, -3.0))
        self.assertEqual(m.influence("x"), 5)
        self.assertEqual(m.limit("x", 0.5).influence("x"), 0.5)
        with self.assertRaises(ValueError):
            m.limit("x", -1)
        with self.assertRaises(ValueError):
            Constraints(caps=(("x", 0.5),)).check(m)
        with self.assertRaises(ValueError):
            Constraints((("x", -1),)).check(m)

    def test_bad_constraints(self):
        for args in [
            ((("x", 0),), ()),
            ((("x", 1), ("x", 1)), ()),
            ((), (("x", -0.1),)),
            ((), (("x", 1), ("x", 3))),
        ]:
            with self.assertRaises(ValueError):
                Constraints(*args)

    def test_envelope_interior_extrema(self):
        m = Model((X, Y), (1.0, 3.0, 10.0, -3.0, 2.0, 1.0))
        result = envelope(m, {"x": (-0.5, 1), "y": (1, 4)})
        self.assertEqual(result.evaluated, 6)
        self.assertEqual(result.maximum.output, 10)
        self.assertEqual(result.minimum.output, -3)
        self.assertEqual(m.predict(dict(result.maximum.inputs)), 10)
        self.assertEqual(envelope(m, {"x": (0, 0), "y": (1, 1)}).evaluated, 1)

    def test_envelope_random_box(self):
        m = Model((X, Y, Z), tuple(range(12)))
        intervals = {"x": (-0.25, 1.0), "y": (0, 2.0), "z": (6, 7)}
        bounds = envelope(m, intervals)
        for xs in product((-0.25, 0, 0.5, 1), (0, 1.3, 2), (6, 6.4, 7)):
            self.assertLessEqual(bounds.minimum.output, m(*xs))
            self.assertGreaterEqual(bounds.maximum.output, m(*xs))

    def test_box_errors(self):
        for box in [
            {"x": (1, 2)},
            {"x": (1, 0), "y": (0, 2)},
            {"x": (0, 1), "y": (0, math.inf)},
        ]:
            with self.assertRaises(ValueError):
                envelope(M, box)
        with self.assertRaises(ValueError):
            envelope(M, {"x": (-1, 1), "y": (0, 10)}, max_points=2)
