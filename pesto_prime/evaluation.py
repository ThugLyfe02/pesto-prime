"""Auditable offline judge aggregation and paired evaluation."""
from collections import defaultdict
from dataclasses import dataclass
import math
import random
from statistics import mean


@dataclass(frozen=True)
class Criterion:
    id: str
    requirement: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self):
        if not self.id.strip() or not self.requirement.strip() or not self.evidence_ids:
            raise ValueError("criterion requires ID, requirement and evidence")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("duplicate evidence ID")


def panel_score(criteria, verdicts, evidence_ids):
    """Return consensus pass fraction; ambiguous criteria remain unscored."""
    criteria = tuple(criteria)
    ids = {c.id for c in criteria}
    if not ids or len(ids) != len(criteria):
        raise ValueError("missing or duplicate criteria")
    known = set(evidence_ids)
    if any(not set(c.evidence_ids) <= known for c in criteria):
        raise ValueError("criterion lacks answer evidence")
    if len(verdicts) < 2:
        raise ValueError("at least two distinct judges required")
    if any(not isinstance(v, dict) or set(v) != ids or any(
        type(x) is not bool for x in v.values()) for v in verdicts.values()):
        raise ValueError("each judge must return exactly one boolean per criterion")
    votes = {i: sum(v[i] for v in verdicts.values()) for i in sorted(ids)}
    n = len(verdicts)
    consensus = {i: (True if count == n else False if count == 0 else None)
                 for i, count in votes.items()}
    graded = [v for v in consensus.values() if v is not None]
    return {
        "raw_reward": sum(votes.values()) / (n * len(ids)),
        "consensus_reward": sum(graded) / len(graded) if graded else None,
        "coverage": len(graded) / len(ids),
        "lower_bound": sum(v is True for v in consensus.values()) / len(ids),
        "upper_bound": sum(v is not False for v in consensus.values()) / len(ids),
        "verdicts": consensus,
    }


def audit_triplet(reference, alternative, invalid):
    """Check recognition of valid alternatives and rejection of invalid controls."""
    if any(not math.isfinite(v) or not 0 <= v <= 1
           for v in (reference, alternative, invalid)):
        raise ValueError("scores must lie in [0, 1]")
    checks = {"valid_floor": min(reference, alternative) >= .7,
              "alternative_parity": abs(reference - alternative) <= .1 + 1e-12,
              "invalid_rejection": invalid <= .1}
    return {**checks, "passed": all(checks.values())}


def paired_report(records, *, samples=2000, seed=0):
    """Cluster bootstrap at paper level; avoid false precision from variants."""
    if type(samples) is not int or samples < 100:
        raise ValueError("at least 100 resamples required")
    by_paper = defaultdict(list)
    seen = set()
    for row in records:
        key = row["id"]
        if key in seen:
            raise ValueError("duplicate paired task")
        seen.add(key)
        a, b = row["baseline"], row["candidate"]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (a, b)):
            raise ValueError("score outside [0, 1]")
        by_paper[row["paper_id"]].append(b - a)
    if len(by_paper) < 2:
        raise ValueError("at least two independent paper clusters required")
    deltas = [mean(by_paper[k]) for k in sorted(by_paper)]
    rng = random.Random(seed)
    boot = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(samples))
    return {"papers": len(deltas), "tasks": len(seen), "paper_macro_delta": mean(deltas),
            "ci95": [boot[int(.025 * samples)], boot[int(.975 * samples)]],
            "seed": seed, "resamples": samples}
