"""Offline lexical overlap screening for human-reviewed scientific corpora.

This is a contamination indicator, not a semantic similarity or licensing oracle.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math
import re
import unicodedata
from .core import digest


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _probability(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite probability")
    return value


def normalize(text):
    """Unicode-normalized word tokens; deliberately not semantic embeddings."""
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def shingles(tokens, width):
    if len(tokens) < width:
        return frozenset({tokens}) if tokens else frozenset()
    return frozenset(tokens[i:i + width] for i in range(len(tokens) - width + 1))


@dataclass(frozen=True)
class Passage:
    id: str
    family_id: str
    split: str
    text: str

    def __post_init__(self):
        for name in ("id", "family_id", "text"):
            _string(getattr(self, name), name)
        if self.split not in {"sft", "rl", "test"}:
            raise ValueError("unknown partition")
        if not normalize(self.text):
            raise ValueError("passage has no word tokens")


@dataclass(frozen=True)
class AuditPolicy:
    width: int = 4
    threshold: float = .65
    max_candidates: int = 100_000

    def __post_init__(self):
        if type(self.width) is not int or not 1 <= self.width <= 20:
            raise ValueError("width must be an integer between 1 and 20")
        if _probability(self.threshold, "threshold") == 0:
            raise ValueError("threshold must be greater than zero")
        if type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("candidate budget must be positive")


def audit_passages(passages, policy=AuditPolicy()):
    """Exact Jaccard on indexed candidates; fail closed if budget is exceeded.

    For positive thresholds, every matching pair shares a shingle. A posting
    index avoids comparisons between passages with no common shingles.
    """
    rows = sorted(passages, key=lambda p: p.id)
    if not rows:
        raise ValueError("empty corpus")
    if len({p.id for p in rows}) != len(rows):
        raise ValueError("duplicate passage identity")
    families = defaultdict(set)
    index = defaultdict(list)
    normalized = {}
    terms = {}
    matches = []
    checked = 0
    truncated = False
    threshold = Fraction(str(policy.threshold))
    for p in rows:
        families[p.family_id].add(p.split)
        normalized[p.id] = normalize(p.text)
        terms[p.id] = shingles(normalized[p.id], policy.width)
    for p in rows:
        candidates = set()
        for token in terms[p.id]:
            for other in index[token]:
                if other.split != p.split:
                    candidates.add(other.id)
                    if checked + len(candidates) > policy.max_candidates:
                        truncated = True
                        break
            if truncated:
                break
        if truncated:
            break
        for other in sorted(candidates):
            checked += 1
            intersection = len(terms[p.id] & terms[other])
            union = len(terms[p.id] | terms[other])
            if intersection * threshold.denominator >= union * threshold.numerator:
                matches.append({
                    "left": other, "right": p.id,
                    "jaccard": intersection / union,
                    "normalized_exact": normalized[p.id] == normalized[other],
                })
        for token in terms[p.id]:
            index[token].append(p)
    violations = sorted(k for k, v in families.items() if len(v) > 1)
    return {
        "policy": {"width": policy.width, "threshold": policy.threshold,
                   "max_candidates": policy.max_candidates},
        "corpus_hash": digest([[p.id, p.family_id, p.split, p.text] for p in rows]),
        "passages": len(rows), "candidate_pairs_checked": checked,
        "complete": not truncated, "family_violations": violations,
        "overlap_matches": matches,
        "status": "incomplete" if truncated else "review_required" if matches or violations else "clear",
        "scope": "lexical cross-partition screening only",
    }
