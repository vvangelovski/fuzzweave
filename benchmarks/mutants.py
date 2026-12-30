"""Single arithmetic substitutions on seven decision-critical modules in private copies."""

import ast
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

OPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}


def candidates():
    for name in (
        "core",
        "inference",
        "sensitivity",
        "control",
        "pareto",
        "hybrid",
        "many",
    ):
        tree = ast.parse(Path(f"src/fuzzweave/{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and type(node.op) in OPS:
                before = node.op
                node.op = OPS[type(before)]()
                yield name, node.lineno, type(before).__name__, ast.unparse(tree)
                node.op = before


def run(row):
    name, line, op, code = row
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(
            "src/fuzzweave",
            root / "fuzzweave",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (root / "fuzzweave" / f"{name}.py").write_text(code)
        env = dict(os.environ, PYTHONPATH=tmp)
        command = [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "tests.test_core",
            "tests.test_scientific.Inference",
            "tests.test_scientific.Control",
            "tests.test_v2.Safety",
            "tests.test_precision",
            "tests.test_mac",
            "tests.test_labs",
            "tests.test_m90",
        ]
        try:
            p = subprocess.run(
                command,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            if op == "baseline":
                raise
            return {
                "module": name,
                "line": line,
                "op": op,
                "detected": False,
                "reason": "timeout",
            }
        return {
            "module": name,
            "line": line,
            "op": op,
            "detected": p.returncode != 0,
            "reason": p.stderr[-160:] if p.returncode else "",
        }


if __name__ == "__main__":
    if run(("core", 0, "baseline", Path("src/fuzzweave/core.py").read_text()))[
        "detected"
    ]:
        raise RuntimeError("baseline failed")
    with ThreadPoolExecutor(4) as pool:
        print(json.dumps(list(pool.map(run, candidates()))))
