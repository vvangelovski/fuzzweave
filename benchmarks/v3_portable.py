"""Compile generated modules locally. Requires GCC and Rust on PATH."""

import ctypes
import json
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from fuzzweave import Axis, Model
from fuzzweave.fast import native
from fuzzweave.portable import export


def verify(d, bits, rng):
    axes = tuple(Axis(str(j), (-0.7, 0.1, 1.2), ("a", "b", "c")) for j in range(d))
    m = Model(axes, tuple(rng.uniform(-3, 3) for _ in range(3**d)))
    rows = list(product(*[a.knots for a in axes])) + [
        tuple(rng.uniform(-2.0, 2.0) for _ in axes) for _ in range(5000)
    ]
    expected = [m(*r) for r in rows]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)

        def run(*cmd):
            subprocess.run(cmd, cwd=folder, check=True)

        (folder / "model.c").write_text(export(m, target="c", precision=bits))
        (folder / "model.rs").write_text(export(m, target="rust", precision=bits))
        run(
            "gcc",
            "-std=c11",
            "-Wall",
            "-Werror",
            "-O2",
            "-shared",
            "-fPIC",
            "model.c",
            "-o",
            "c.so",
        )
        run("rustc", "--crate-type", "rlib", "--crate-name", "policy", "-O", "model.rs")
        (folder / "wrap.rs").write_text(
            'extern crate policy;\n#[no_mangle] pub extern "C" fn fw_predict(x:&[policy::Real;'
            + str(d)
            + "])->policy::Real{policy::predict(x)}"
        )
        run(
            "rustc",
            "--crate-type",
            "cdylib",
            "--extern",
            "policy=libpolicy.rlib",
            "-O",
            "wrap.rs",
            "-o",
            "rust.so",
        )
        real = ctypes.c_float if bits == 32 else ctypes.c_double
        for lang in ["c", "rust"]:
            f = ctypes.CDLL(str(folder / (lang + ".so"))).fw_predict
            f.argtypes = [ctypes.POINTER(real)]
            f.restype = real
            err = max(
                abs(f((real * d)(*r)) - y) for r, y in zip(rows, expected, strict=True)
            )
            if not err < (1e-5 if bits == 32 else 1e-12):
                raise AssertionError(err)
            print(json.dumps([d, bits, lang, len(rows), err]))


def speed():
    from examples.workers import TEMPLATE as m

    rng = random.Random(234)
    rows = [(rng.random() * 130, rng.random() * 80) for _ in range(100000)]
    expected = [m(*r) for r in rows]
    for label, fn in [
        ("python", lambda: [m(*r) for r in rows]),
        ("native", lambda: native(m, rows)),
    ]:
        times = []
        for _ in range(10):
            t = time.perf_counter()
            ys = fn()
            times.append(time.perf_counter() - t)
            if any(abs(x - y) > 1e-12 for x, y in zip(ys, expected, strict=True)):
                raise AssertionError(label)
        print(json.dumps([label, sys._is_gil_enabled(), statistics.median(times[1:])]))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: native(m, rows[:100]), range(100)))
        if not all(y == results[0] for y in results):
            raise AssertionError("race")


if __name__ == "__main__":
    if "--speed" in sys.argv:
        speed()
    else:
        for n in [1, 2, 3, 4]:
            for b in [32, 64]:
                verify(n, b, random.Random(n))
