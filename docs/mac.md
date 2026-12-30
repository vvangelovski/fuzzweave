# Mac development snapshot, 30 December 2026

Fuzzweave 0.4.0.dev0 runs on Apple silicon CPython 3.15.2. See [M90 verification](M90.md) for the completed engineering checks and fresh comparisons. The local source includes experimental methods and partial comparisons. No package was published.

## Try it

From the project directory, use the supplied virtual environment or create a Python 3.15 environment. Run the following with the environment active.

```sh
export PYTHONPATH=src
python -m examples.mac_tutorial
python -m examples.process_labs
python -m unittest
```

The tutorial evolves a single-feature partition, reserves separate validation and test rows, reloads the dense model, checks a missing feature and finds a one-coordinate change. It then searches a conditional integer space. The second example evaluates five fixed controllers on three nonlinear plants. The verification command needs the original checkout with proof data.

## Migration from 0.3

Dense model and expression JSON schemas are unchanged. Examples from the original serializers live in proof/mac. No conversion is required. Seeded NSGA-II, NSGA-III and MOEA/D trajectories change. Keep the 0.3 code to replay past searches. The previous NSGA-II implementation cleared the parents before ranking. The new version ranks both generations and removes identical solutions. Existing simulation calls still use the fixed sample interval. Optional intervals change the time weights and derivative denominator, with delay still measured in samples.

For L-SHADE, jSO-style search and restart CMA, population times generations is the evaluation budget. History has one entry per actual batch, including a partial last batch. Patience can shorten differential evolution. Restart CMA uses its own stagnation trigger and requires repeat counts dividing the budget. The new methods are experimental implementations. The alternating small and large restart schedule simplifies BIPOP allocation.

## M61–M65

Ten matched seeds, population 40, 30 generations and 1,200 calls per run. Lower IGD and higher area are better. All rows after M60 include elitism and deduplication. The blend row combines those changes, so it cannot isolate their individual effects.

| Variation | ZDT1 IGD | WFG1 IGD | Convex area |
|---|---:|---:|---:|
| M60 replay | 0.93986 | 1.19696 | 1.02267 |
| Blend + Gaussian | 0.10709 | 1.18087 | 1.03111 |
| SBX + Gaussian | 0.03090 | 1.17092 | 1.03206 |
| Blend + polynomial | 0.26758 | 1.16383 | 1.03093 |
| SBX + polynomial, default | 0.09643 | 1.12387 | 1.03186 |
| Archived pymoo | 0.16050 | 1.12390 | — |

The default wins 7/10 ZDT1 and 4/10 WFG1 pairs against historical pymoo. WFG1 is effectively tied by median. The dependency-free evaluator reproduced all 20 archived Fuzzweave IGDs within 1e-15. WFG1 uses the historical sampled reference, sensitive to rounding before the fractional power. Ignore preliminary-sbx.jsonl for comparison because it predates that correction. The later M90 pymoo rerun confirmed these scores.

Use many.layered for inner directions and many.many for hyperplane normalization with a singular-front fallback or adaptive MOEA/D. environmental.optimize offers spea2, sms (two objectives) and rvea (fixed references). environmental.archive returns epsilon-box representatives. These variants have smoke tests. Comparative quality remains open. DTLZ2 median IGD was 0.02536 for NSGA-II, 0.04600 for NSGA-III and 0.03346 for MOEA/D. Constrained convex NSGA-II achieved median area 0.98860. The constrained case still lacks an external comparison.

## M66–M70

Run benchmarks.mac_scalar to regenerate 500 seeds per method per shifted five-dimensional function. Each row records function, seed, method, loss, seconds, calls, JADE batches and SHADE batches. The de_portfolio selector spends its first two batches trying both methods within the same 320 calls. Median losses follow.

| Function | JADE | SHADE | L-SHADE | jSO-style | Selector |
|---|---:|---:|---:|---:|---:|
| Ellipsoid | 26.136 | 35.444 | 2.269 | 1.660 | 26.364 |
| Rastrigin | 14.303 | 14.353 | 8.771 | 12.716 | 14.009 |
| Rosenbrock | 18.917 | 22.845 | 4.937 | 4.038 | 18.364 |
| Sphere | 0.1093 | 0.1458 | 0.00774 | 0.00527 | 0.11171 |

The selector never leads. For this budget start with a shrinking population. spaces.restart uses diagonal covariance and median repeats. spaces.decode accepts ranges, real bounds, categorical tuples, earlier-field conditions and a repair callback. Full BBOB and CEC validation remains open. benchmarks.v3_suite extends the selected historical tasks to the new methods.

## M71–M80

hybrid.train searches knot count and positions and perturbs outputs, then fits consequents with regularized gradients and validation stopping. It currently supports one input. hybrid.reduce_type2 bounds weighted averages over independent firing intervals. envelope enumerates combinations of missing-axis knots, which can be expensive. calibrate uses held-out residuals and assumes exchangeable data for marginal split-conformal coverage. audit separates whole-table guarantees from observed extrema. counterfactual minimizes absolute change along one axis in its original units.

discovery.lexicase supports typed crossover, size limits, constant mutation, optional least-squares affine scaling and a physical residual. symmetry and conservation test supplied points. They cannot prove physical laws. discriminate updates Gaussian hypothesis weights and selects an affordable observation by disagreement per cost. trajectory integrates from one initial value without teacher forcing.

On 10 seeds, 2,560 candidate evaluations each, the initial Nguyen-1 and Nguyen-5 median extrapolation MSEs were 1.857 and 0.591. With structural variation, immigrants and affine scaling they reached 2.79e-31 and 0.02738. The gplearn results use RMSE. See M90 for comparisons on a common scale. Affine fitting adds work per candidate. These two tasks informed development and need independent replication. On scalar decay, free-run MSE worsened from 5.72e-6 to 7.37e-6. The true coefficient was -0.8 and the fitted one was -0.79638.

Run benchmarks.mac_science with --pysindy for the optional comparison. benchmarks.external_regression accepts a local numeric CSV with a unique header and target last. Choose --method fw, gplearn or pysr and match --seed across runs. The CSV adapter was smoke-tested with a synthetic linear function. PySINDy and gplearn were rerun for M90. PySR, Feynman and SRBench comparisons remain open. PySR also needs a configured Julia environment.

## M81–M89

control.simulate accepts intervals and sensor bias alongside delay and noise. labs.twin fits a two-coefficient discrete model without intercept. The labs are illustrative scalar simulations. Fixed unit-reference policies face disturbances of ±0.3 and ±0.6 with common seeded noise and a one-sample delay. Mean composite loss follows.

| Lab | PID | Fuzzy | Hybrid | LQR | Predictive |
|---|---:|---:|---:|---:|---:|
| Thermal | 1.489 | 1.059 | 1.410 | 1.288 | 1.519 |
| Microgrid | 1.024 | 0.946 | 0.912 | 1.311 | 1.541 |
| Manufacturing | 1.164 | 0.762 | 1.067 | 0.989 | 1.178 |

LQR and constant-input predictive control use a nominal thermal model for every lab. Controller tuning budgets were not matched. M85 uses an ordered 80/20 split of real Mac benchmark runtimes for a shift diagnostic. Independent physical datasets are still needed.

The new linear Rust kernel matched Python on 1,001 points. Both PyO3 wheels passed the parity tests. experiments.trials caches one scalar result per seed with atomic replacement. Use a fresh directory for each objective, configuration and version. Supply an executor for ordered parallel results. Retrying after interruption may repeat uncommitted evaluations. The optional sklearn.FuzzyRegressor uses the last quarter of one-column training data for validation. Its clone and prediction test passed with the sklearn extra.

## M90 verification

[Current results and reproduction instructions](M90.md) supersede the dependency-limited first run. The original evidence remains in proof/mac. New results are under proof/mac/m90.
