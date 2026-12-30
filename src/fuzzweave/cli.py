"""Inspect, compile and activate local models."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .core import Model, _reject, _unique
from .runtime import Release, build_module
from .sensitivity import envelope


def main() -> None:
    parser = argparse.ArgumentParser(prog="fuzzweave")
    parser.add_argument(
        "action",
        choices=(
            "inspect",
            "predict",
            "explain",
            "range",
            "build",
            "activate",
            "serve-once",
        ),
    )
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "inputs",
        nargs="?",
        help="JSON inputs or destination path for build and activate",
    )
    args = parser.parse_args()
    try:
        text = args.model.read_text(encoding="utf-8")
        if args.action in ("activate", "serve-once"):
            r = Release.from_json(text)
            if args.inputs is None:
                parser.error("missing destination or inputs")
            if args.action == "activate":
                r.activate(Path(args.inputs))
            else:
                query = json.loads(
                    args.inputs, object_pairs_hook=_unique, parse_constant=_reject
                )
                if not isinstance(query, dict):
                    raise ValueError("expected object")
                print(json.dumps(r.predict(query), allow_nan=False))
            return
        model = Model.from_json(text)
        if args.action == "build":
            if not args.inputs:
                parser.error("provide a new directory")
            print(build_module(model, Path(args.inputs)))
            return
        result: object
        if args.action == "inspect":
            if args.inputs is not None:
                parser.error("inspect takes only a file")
            result = {
                "rules": len(model.values),
                "axes": {
                    a.name: {
                        "influence": model.influence(a.name),
                        "increasing": model.monotone(a.name),
                        "decreasing": model.monotone(a.name, increasing=False),
                    }
                    for a in model.axes
                },
            }
        else:
            if args.inputs is None:
                parser.error("provide inputs as a JSON object")
            inputs = json.loads(
                args.inputs, object_pairs_hook=_unique, parse_constant=_reject
            )
            if not isinstance(inputs, dict):
                raise ValueError("expected JSON object")
            if args.action == "predict":
                result = model.predict(inputs)
            elif args.action == "explain":
                result = asdict(model.explain(inputs))
            else:
                result = asdict(envelope(model, inputs))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
