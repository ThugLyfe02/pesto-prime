"""Local JSON-only commands. No external model calls or code execution."""
import argparse
import json
from pathlib import Path
from .core import PaperGraph, compile_cuts, materialize
from .corpus import manifest
from .evaluation import paired_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["compile", "split", "compare"])
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as f:
        data = json.load(f)
    if args.command == "compile":
        g = PaperGraph.from_dict(data)
        result = [materialize(g, cut) for cut in compile_cuts(g)]
    elif args.command == "split":
        result = manifest(data)
    else:
        result = paired_report(data)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
