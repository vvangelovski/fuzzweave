# Local verification

From an unpacked source release, use CPython 3.15, uv, Ruff and mypy. Build from source without publishing.

```sh
uv build
ruff check src tests benchmarks examples
ruff format --check src tests benchmarks examples
uv venv --python 3.15 .check
uv pip install --python .check/bin/python dist/fuzzweave-0.4.0a1-py3-none-any.whl
.check/bin/python -m unittest
.check/bin/python -m examples.irrigation
.check/bin/python -m examples.workers
.check/bin/python -m benchmarks.properties
uv pip install --python .check/bin/python numpy sympy hypothesis scikit-learn scikit-learn-stubs
.check/bin/python -m unittest
.check/bin/python -m examples.latency
mypy --strict --python-executable .check/bin/python src
```

Repeat in a separate environment with the free-threaded interpreter. Confirm that sys._is_gil_enabled() is false before interpreting a result as free-threaded. The core suite skips the NumPy cases when the extra is absent. Process tests use the spawn context. On hosts without process creation, those tests require a different environment. An empty source root is unnecessary because the distribution uses a src layout. Avoid setting PYTHONPATH when testing an installed wheel.

A successful test run does not certify every input, numerical regime or third-party integration. The project includes no remote service, external database requirement, hardware integration, publishing credentials or deployment scripts.

For statement coverage in the unpacked source root, install coverage 7.18.1 into a separate test environment with NumPy. Run the commands below. These source tests are separate from the two installed-wheel test runs.

```sh
export PYTHONPATH=src
python -m coverage erase
python -m coverage run -m unittest
python -m coverage combine
python -m coverage report -m
unset PYTHONPATH
```

For lint checks in a parent directory with exclusion patterns, supply explicit paths so the tool cannot silently skip a nested source archive.

```sh
ruff check src/fuzzweave/*.py benchmarks/*.py examples/*.py tests/*.py
ruff format --check src/fuzzweave/*.py benchmarks/*.py examples/*.py tests/*.py README.md docs/*.md
```

## Optional acceleration

With Rust, maturin and both CPython interpreters available, run the following in native. Install the wheel matching the interpreter with uv pip install in the same environment as the core wheel. Then run the full unittest suite from the source root. Optional generated tests require Hypothesis. They are omitted if unavailable.

```sh
cargo fmt --check
cargo clippy --release --locked -- -D warnings
maturin build --release --locked --compatibility linux -i python3.15 python3.15t
```

For the benchmark suite, see [the comparison protocol](M31-M60.md). The project does not install benchmark competitors as runtime dependencies.
