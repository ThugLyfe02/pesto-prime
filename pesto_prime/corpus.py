"""Deterministic corpus partitioning and lineage checks."""
from collections import defaultdict
from hashlib import sha256
from .core import digest


def split_corpus(records, seed="pesto-prime-v1"):
    """Group by canonical family; reserve every declared held-out family."""
    records = tuple(records)
    groups = defaultdict(list)
    seen = set()
    for r in records:
        for key in ("paper_id", "family_id", "content_hash"):
            if not isinstance(r[key], str) or not r[key].strip():
                raise ValueError(f"missing {key}")
        if any(type(r.get(flag, False)) is not bool for flag in ("holdout", "curated")):
            raise ValueError("partition flags must be boolean")
        if r["paper_id"] in seen:
            raise ValueError("duplicate paper")
        seen.add(r["paper_id"])
        groups[r["family_id"]].append(r)
    result = {}
    for family, rows in sorted(groups.items()):
        holdout = any(r.get("holdout", False) for r in rows)
        split = "test" if holdout else (
            "sft" if int(sha256(f"{seed}:{family}".encode()).hexdigest(), 16) % 2 == 0 else "rl")
        if not holdout and any(r.get("curated", False) for r in rows):
            split = "rl"
        for r in rows:
            result[r["paper_id"]] = split
    hashes = {}
    for r in records:
        split = result[r["paper_id"]]
        previous = hashes.setdefault(r["content_hash"], split)
        if previous != split:
            raise ValueError("exact content leakage across splits")
    return result


def manifest(records, seed="pesto-prime-v1"):
    rows = sorted(records, key=lambda r: r["paper_id"])
    splits = split_corpus(rows, seed)
    return {"seed": seed, "splits": splits, "corpus_hash": digest(rows),
            "manifest_hash": digest([seed, rows, splits])}
