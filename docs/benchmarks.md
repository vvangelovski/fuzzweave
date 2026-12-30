# Reproduction protocol

These experiments use generated data and deliberately chosen loss functions. Scores are meaningful within a study only. The earlier fuzzy experiment is the source for the weather generator and loss. We used new seeds and different optimization settings. Do not pool studies.

## Weather and sensor failures

Start with 24 synthetic 60-day histories split evenly between nominal and hotter, noisier conditions. Each policy sees measured soil moisture and the rain index. The true state updates after the action and affects future inputs. Daily loss is dose plus 24 times squared shortfall below 0.42, plus 8 times squared excess above 0.77. Doses are capped at 0.28 soil units. The four saved metrics per scenario are loss, average dose, mean squared shortfall and mean squared excess.

Compare a clipped affine feedback controller with three parameters against a monotone 3 by 3 fuzzy rule table with nine actions and six learned peak locations. Each trial trains both methods four ways.

| Treatment | Training conditions |
|---|---|
| base | Mixed nominal and shifted weather |
| cap | Same weather with forecast influence capped at 0.25 of maximum dose |
| fault | Replace four training forecasts with two stuck-high and two inverted histories |
| both | Combine the cap and those four faulty histories |

Use 32 proposals over 48 generations per policy and 8 elite survivors. Both families use the same seeds, histories and evaluation counts. The cap is applied during optimization. The feedback slope is clipped at 0.25. This decoder gives many raw vectors the same slope and can affect search efficiency. The fuzzy decoder limits each row from the low-forecast endpoint. A shared seed does not imply identical proposals across dimensions.

Each scenario evaluates 64 fresh histories. Test regular and shifted weather, a stuck-high, inverted or stuck-low forecast on nominal weather, a 14-day stuck-high interval in shifted weather, and a three-day forecast lag in shifted weather. In the lagged histories the first observation repeats until lagged data exist. The last three faults were absent from training. The novel worst score averages each trial's largest loss across stuck-low, burst and lag. Worst includes all seven scenarios. These stress metrics do not imply any real fault frequency. The clock budget is checked between batches of four trials. Repeat with the observed trial count and no time limit.

## Queue scaling

Each trace has 48 intervals and starts with four workers. Each worker handles eight jobs per interval. The next worker count is rounded and clipped to 1 through 12. Interval cost equals worker count plus 0.20 times remaining queue length plus 0.45 times absolute staffing change. Remaining jobs also incur a terminal penalty of one each. Three scenarios cover regular load, a 12-interval surge and a 12-interval telemetry outage. The risk score is 60% of mean scenario cost plus 40% of the maximum. Lower is better.

Optimization uses four training traces per scenario and 96 unseen traces per scenario. All three search methods start from the same 32 tables including the hand policy. Each receives exactly 1,024 calls including duplicate proposals, and uses identical input peaks, monotonic repair, influence cap, training traces and objective. Random search samples the rest uniformly. DEAP uses tournament size 3, bounded simulated binary crossover at probability 0.8, bounded polynomial mutation at per-gene probability 1/9, distribution index 15 and elitist selection from parents and offspring. Fuzzweave uses its default mutation mixture with 8 survivors and 3 immigrants. Baselines use the hand policy and a rounded formula (queue + observed arrivals)/8. They incur no training calls.

These results compare these particular search strategies. DEAP is a configurable framework. This experiment does not establish a framework-wide ranking. The methods rotate execution order. Training times exclude scenario generation and held-out evaluation. Benchmarks share a host with other jobs.

## Aggregation and replay

Run commands from the source root after installing the wheel. Create an empty working directory called runs. Install DEAP 1.4.4, NumPy 2.6.0 and SciPy 1.18.1 in a separate benchmark environment for the queue comparison and the array timing benchmark. Keep the core environment clean. Use the recorded stress trial count in place of N.

```sh
mkdir -p runs
python3.15t -m benchmarks.stress runs/stress.jsonl --workers 4 --trials N
python -m benchmarks.compare runs/workers.jsonl --trials 360
python -m benchmarks.summary runs/stress.jsonl
python -m benchmarks.summary runs/workers.jsonl
python -m benchmarks.replay runs/stress.jsonl
python -m benchmarks.replay runs/workers.jsonl
python -m benchmarks.properties --count 100000
OPENBLAS_NUM_THREADS=1 python -m benchmarks.batch
```

The summary and replay commands need no third-party dependencies beyond the local wheel. Each paired difference is reference minus challenger. Percentile intervals use 3,000 bootstrap samples of complete paired trials and seed 34342. They are descriptive, with no multiple-testing adjustment. Replay reconstructs test worlds and verifies saved metrics within relative tolerance 1e-12 or absolute tolerance 1e-13. It checks the same simulator and cannot establish that the simulator represents reality.

## Batch interpolation

The optional benchmark rotates five methods across 15 timed tables following one warm-up. It evaluates the same 100,000 points using a 3 by 3 grid. Coordinates can extend outside the peaks. SciPy receives clipped coordinates to match endpoint saturation. The scalar path receives preconverted Python lists. Both one-shot methods include their setup for each new table. The cached path excludes preparing reusable weights. The preclipped SciPy path reuses coordinates and constructs a new interpolator per table. This is a repeated fixed-grid workload. Cached timing does not apply when knots or inputs move.
