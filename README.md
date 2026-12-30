<p align="center">
  <img src="docs/assets/fuzzweave.png" width="112" height="112" alt="Two interwoven fuzzy membership curves">
</p>

<h1 align="center">Fuzzweave</h1>

<p align="center"><strong>Evolutionary optimization, interpretable fuzzy systems and scientific discovery in Python.</strong></p>

<p align="center">
  <a href="https://github.com/vvangelovski/fuzzweave/actions/workflows/ci.yml"><img src="https://github.com/vvangelovski/fuzzweave/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.15%2B-4361c2" alt="Python 3.15+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-138473" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="docs/guide.md">Guide</a> ·
  <a href="examples/">Examples</a> ·
  <a href="docs/scientific.md">Scientific computing</a> ·
  <a href="docs/M90.md">Benchmarks</a>
</p>

A worker pool recommends six workers. **Which rules produced six? How far could the answer move if the arrival-rate sensor failed?** Fuzzweave lets you answer both questions with the same model you deploy.

The core has **zero runtime dependencies**. Use it to build and fit fuzzy decision tables, or use the seeded optimizers on their own. Optional packages add array evaluation, scientific fitting, scikit-learn integration and Rust acceleration.

## Install

Use Python 3.15 or later. The current version is **0.4.0a1**. APIs and serialization formats may change during the alpha.

```sh
git clone https://github.com/vvangelovski/fuzzweave.git
cd fuzzweave
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Explain a decision

Define four rules at the corners of a queue’s operating range. The model interpolates between them.

```python
from fuzzweave import Axis, Model, Rule, envelope

queue = Axis("queue", (0, 100), ("empty", "full"))
rate = Axis("rate", (0, 60), ("quiet", "busy"))
policy = Model.from_rules(
    (queue, rate),
    [
        Rule(("empty", "quiet"), 1),
        Rule(("empty", "busy"), 5),
        Rule(("full", "quiet"), 7),
        Rule(("full", "busy"), 11),
    ],
)

decision = policy.explain({"queue": 50, "rate": 30})
assert decision.output == 6
for match in decision.matches:
    print(match.rule.when, match.weight, match.contribution)
```

| Queue | Arrival rate | Rule output | Weight | Contribution |
|---|---|---:|---:|---:|
| Empty | Quiet | 1 | 25% | 0.25 |
| Empty | Busy | 5 | 25% | 1.25 |
| Full | Quiet | 7 | 25% | 1.75 |
| Full | Busy | 11 | 25% | 2.75 |
| | **Total** | | **100%** | **6.00** |

Now suppose the arrival-rate sensor goes offline. Keep the queue fixed and let the unknown rate span its full range.

```python
possible = envelope(policy, {"queue": (50, 50), "rate": (0, 60)})
assert (possible.minimum.output, possible.maximum.output) == (4, 8)
```

The recommendation stays between **four and eight workers**. Your application decides how to round and enforce capacity limits. The [worker scaling example](examples/workers.py) shows how to tune a policy against simulated demand.

## Optimize a function

Supply a loss function, bounds and a seed. Smaller losses are better.

```python
from fuzzweave import Search, minimize

result = minimize(
    lambda x: (x[0] - 2) ** 2 + (x[1] + 1) ** 2,
    [(-5, 5), (-5, 5)],
    config=Search(seed=42),
)
print(result.best, result.loss)
```

## Explore the library

| Goal | Start here |
|---|---|
| Fit rules under monotonicity and influence constraints | [Model guide](docs/guide.md) |
| Search for trade-offs across several objectives | [Multi-objective search](docs/advanced.md) |
| Evolve fuzzy partitions and find a minimal one-input change | [Executable tutorial](examples/mac_tutorial.py) |
| Discover equations and validate trajectories | [Scientific guide](docs/scientific.md) |
| Compare five controllers under disturbances | [Process simulations](examples/process_labs.py) |
| Inspect benchmark methods, wins and losses | [Verification report](docs/M90.md) |

## Optional dependencies and tests

```sh
python -m unittest
python -m examples.mac_tutorial

# Scientific extras and generated tests
python -m pip install -e '.[all]' hypothesis

# Optional native extension, requires a Rust toolchain
python -m pip install ./native
python -m unittest
```

See the [verification guide](docs/verification.md) for packaging, coverage and free-threaded testing. The simulations illustrate library behavior and have no field validation.

## License

[Apache License 2.0](LICENSE)
