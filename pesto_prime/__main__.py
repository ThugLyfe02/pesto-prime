"""Local JSON-only commands. No external model calls or code execution."""
import argparse
import json
from pathlib import Path
from .core import PaperGraph, compile_records
from .corpus import manifest
from .evaluation import paired_report
from .audit import Passage, AuditPolicy, audit_passages
from .calibration import calibration_report
from .protocol import Protocol, review_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["compile", "split", "compare", "audit", "calibrate", "benchmark"])
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as f:
        data = json.load(f)
    if args.command == "compile":
        g = PaperGraph.from_dict(data)
        result = compile_records(g)
    elif args.command == "split":
        result = manifest(data)
    elif args.command == "compare":
        result = paired_report(data)
    elif args.command == "audit":
        result = audit_passages([Passage(**p) for p in data["passages"]], AuditPolicy(**data.get("policy", {})))
    elif args.command == "calibrate":
        result = calibration_report(data["records"], **data.get("settings", {}))
    else:
        result = review_benchmark(Protocol.from_dict(data["protocol"]), data["results"])
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
