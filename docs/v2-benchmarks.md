# What the 0.2 experiments show

All experiments use generated data. Comparison settings are fixed per study. Treat medians as measurements on one shared Linux host, not performance guarantees. Results are conditional on the algorithms, bounds, seeds, repair rules and test functions below. We selected no overall winner.

## Queue scaling under load and missing telemetry

We used the worker simulation described in [the original protocol](benchmarks.md) with 120 new paired seeds. Each trained policy used 4 training traces and 96 fresh test traces per scenario. The three scenarios represent ordinary work, a surge and missing telemetry. Lower risk is better. All methods used the same nine-dimensional output bounds and monotonic repair. Each fit received 32 candidates over 32 generations for 1,024 objective calls, counting duplicates. The hand model was excluded from initialization for every optimizer. CMA starts from a centered Gaussian. Other strategies begin uniformly. The previous study used different initial populations and seeds. Its scores should not be pooled with these.

| Strategy | Mean held-out risk | Wins over DEAP | Median seconds per fit |
|---|---:|---:|---:|
| Formula without training | 6.26060 | — | — |
| DEAP | 6.22549 | — | 0.880 |
| Original Fuzzweave search | 6.21924 | 62 | 0.828 |
| Self-adaptive EP | 6.19837 | 69 | 0.875 |
| CMA-ES | 6.19368 | 72 | 0.857 |
| Differential evolution | 6.19084 | 79 | 0.870 |

The DEAP configuration uses tournament selection, bounded simulated binary crossover and polynomial mutation with elitist survival. Fuzzweave DE reduced average risk by 0.03465 relative to DEAP, about 0.56%. The paired 95% bootstrap interval was 0.01011 to 0.05595 in raw risk units. This is an exploratory comparison with 2,000 paired draws and no adjustment for screening multiple methods. Training times exclude holdout scoring. Four process workers ran different trials concurrently.

## Five-dimensional functions

The following numbers are median final losses from 40 seeds per cell. Each run received 1,800 calls on the box [-5, 5] across all coordinates. The shifted sphere has its minimum at 0.37 on every axis. Rosenbrock and Rastrigin use their standard forms. The SciPy comparator is differential_evolution with its default best1bin strategy, immediate updating, explicit uniform initial population, disabled early convergence and no polishing. Fuzzweave DE uses rand/1/bin with deferred updating. Timings include initialization and objective calls. These are cheap scalar functions that highlight dispatch overhead.

| Search | Sphere | Rosenbrock | Rastrigin |
|---|---:|---:|---:|
| Uniform random | 2.165 | 142.27 | 23.34 |
| Original | 0.000987 | 1.756 | **1.385** |
| EP | 0.002671 | 3.319 | 7.439 |
| DE | 0.002696 | 3.522 | 12.459 |
| CMA-ES | **1.05e-10** | 0.3801 | 1.990 |
| SciPy DE | 6.19e-9 | **0.3504** | 2.242 |

On Rosenbrock, median fit times were 16.0 ms for CMA-ES and 51.3 ms for SciPy DE. These different algorithms attained different losses. No timing ratio is a claim about equal-accuracy performance.

## Multi-objective comparison

Both NSGA-II configurations used 40 candidates for 30 generations across 40 seeds. The two losses on the unit square are x² + y² and (1 − x)² + y². The exact front lies at y = 0. Compare dominated area against the fixed reference (1.1, 1.1), where larger is better. The analytical maximum is 1.21 − 1/6, or about 1.04333.

| Implementation | Median dominated area | Median seconds |
|---|---:|---:|
| Fuzzweave | 1.01875 | 0.0861 |
| DEAP | 1.03123 | 0.0841 |

DEAP led on both medians. Its tournament, simulated binary crossover and polynomial mutation differ from Fuzzweave's rank and crowding tournaments, blend crossover and Gaussian mutation. This is a single smooth unconstrained front. Constraint handling was unit-tested separately.

## Symbolic regression and targeted retraining

Forty runs per task used the 11 integers from −5 to 5, a maximum tree depth of five and 3,200 candidates. Evaluation used a disjoint quarter-step grid from −12 to 12 excluding training rows. With a maximum absolute error below 1e-10 on both sets, 32 of 40 runs recovered the quadratic x² + 2 and 12 of 40 recovered absolute value. On absolute value, 33 passed training, showing how protected arithmetic and branching can interpolate sparse samples.

A separate refinement study challenged each absolute-value tree on a quarter-step grid from −8 to 8. Up to three rounds each supplied the largest-error witness and retained the previous best tree in the next initial population. Control runs repeated the same number of optimization calls with the original labels. Both arms received 230,400 candidate evaluations in total across 40 paired seeds. The challenge grid and extra labelled rows add work, so the arms were not matched for elapsed time or individual row evaluations.

| Method | Runs below 1e-10 maximum error on 264 new points |
|---|---:|
| Initial tree | 12/40 |
| Further search on original labels | 17/40 |
| Retrain with failing examples | 38/40 |

The independent inputs are (i + 0.13)/11 for integer i from −132 to 131. No input coincides with a training or challenge value. Two runs still failed the challenge. Grid success cannot prove correctness on all real inputs. The benchmark assumes a perfectly reliable labelling function. It should not be extrapolated to measured labels without testing.

## Reproduce

Use a clean environment with the local wheel, Python 3.15.3, NumPy 2.6.0, SciPy 1.18.1 and DEAP 1.4.4. The last two are benchmark dependencies only. Run from the source root. Use a fresh directory to avoid overwriting saved results.

```sh
mkdir evidence
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.strategies > evidence/strategies.json
python -m benchmarks.pareto > evidence/pareto.json
python -m benchmarks.queue_v2 > evidence/queue.jsonl
python -m benchmarks.discovery > evidence/discovery.json
python -m examples.refine > evidence/refine.json
python -m benchmarks.replay_v2
```

To check the supplied measurements instead, extract the evidence ZIP at the source root and only run the final command. The replay recomputes risk, areas and expression errors. The strategy JSON contains losses and timings rather than final vectors. Rerun the full strategy program to reproduce its losses. Float rounding and linear algebra implementations can differ between systems.

## What to test next

Use an actual queue trace with a chronological holdout, recorded worker startup delay and independent measurements of worker cost and tail latency. Freeze the simulator and algorithm choices before opening the holdout. Compare against the running autoscaler in shadow mode. No real queue, telemetry or remote multi-host environment was used here.
