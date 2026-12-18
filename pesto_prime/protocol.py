"""Preregistered benchmark accounting, independent of models or execution."""
from dataclasses import dataclass, asdict
from collections import defaultdict
import math
import random
from statistics import mean
from .core import digest
from .audit import _string, _probability


@dataclass(frozen=True)
class Case:
    id: str
    family_id: str
    category: str
    fixture_hash: str

    def __post_init__(self):
        for key in ("id", "family_id", "category", "fixture_hash"):
            _string(getattr(self, key), key)


@dataclass(frozen=True)
class Protocol:
    name: str
    cases: tuple[Case, ...]
    evaluator_hash: str
    baseline: str
    candidate: str
    minimum_effect: float = .02
    max_cost_ratio: float = 1.25
    resamples: int = 2000
    seed: int = 0

    def __post_init__(self):
        for key in ("name", "evaluator_hash", "baseline", "candidate"):
            _string(getattr(self, key), key)
        if self.baseline == self.candidate:
            raise ValueError("baseline and candidate must differ")
        if type(self.cases) is not tuple or not self.cases or any(
            not isinstance(c, Case) for c in self.cases
        ) or len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("unique immutable cases required")
        if len({c.family_id for c in self.cases}) < 2:
            raise ValueError("at least two independent families required")
        _probability(self.minimum_effect, "minimum_effect")
        if type(self.max_cost_ratio) not in (int, float) or not math.isfinite(
            self.max_cost_ratio
        ) or self.max_cost_ratio <= 0:
            raise ValueError("invalid cost ratio")
        if type(self.resamples) is not int or not 100 <= self.resamples <= 100_000:
            raise ValueError("resamples must be between 100 and 100000")
        if type(self.seed) is not int:
            raise ValueError("seed must be integer")

    @property
    def fingerprint(self):
        body = asdict(self)
        body["cases"] = sorted(body["cases"], key=lambda c: c["id"])
        return digest(body)

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, "cases": tuple(Case(**c) for c in data["cases"])})


def review_benchmark(protocol, results):
    """Require complete, protocol-bound paired outcomes; retain every failure."""
    expected = {c.id: c for c in protocol.cases}
    observed = {}
    protocol_hash = protocol.fingerprint
    for row in results:
        key = (row["case_id"], row["arm"])
        if key in observed:
            raise ValueError("duplicate result")
        if key[0] not in expected or key[1] not in {protocol.baseline, protocol.candidate}:
            raise ValueError("unexpected case or arm")
        if row["protocol_hash"] != protocol_hash or row["fixture_hash"] != expected[key[0]].fixture_hash:
            raise ValueError("protocol or fixture mismatch")
        if row["evaluator_hash"] != protocol.evaluator_hash:
            raise ValueError("evaluator mismatch")
        if row["status"] not in {"ok", "failed"}:
            raise ValueError("unrecognized result status")
        score = _probability(row["score"], "score")
        if row["status"] == "failed" and score != 0:
            raise ValueError("failed results must be scored zero")
        cost = row["cost"]
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            raise ValueError("cost must be finite and nonnegative")
        _string(row["artifact_hash"], "artifact_hash")
        observed[key] = row
    if len(observed) != 2 * len(expected):
        raise ValueError("incomplete benchmark: all registered cases and arms are required")
    families = defaultdict(list)
    slices = defaultdict(list)
    costs = {protocol.baseline: 0., protocol.candidate: 0.}
    failures = {protocol.baseline: 0, protocol.candidate: 0}
    for c in sorted(protocol.cases, key=lambda c: c.id):
        baseline, candidate = (observed[c.id, arm] for arm in (protocol.baseline, protocol.candidate))
        delta = candidate["score"] - baseline["score"]
        families[c.family_id].append(delta)
        slices[c.category].append(delta)
        for arm, row in ((protocol.baseline, baseline), (protocol.candidate, candidate)):
            costs[arm] += row["cost"]
            failures[arm] += row["status"] == "failed"
    cluster_deltas = [mean(v) for _, v in sorted(families.items())]
    rng = random.Random(protocol.seed)
    draws = sorted(mean(rng.choices(cluster_deltas, k=len(cluster_deltas)))
                   for _ in range(protocol.resamples))
    low, high = draws[int(.025 * len(draws))], draws[int(.975 * len(draws))]
    ratio = costs[protocol.candidate] / costs[protocol.baseline] if costs[protocol.baseline] else None
    effect = mean(cluster_deltas)
    checks = {
        "minimum_effect": effect >= protocol.minimum_effect,
        "positive_lower_interval": low > 0,
        "cost_ceiling": ratio is not None and ratio <= protocol.max_cost_ratio,
        "no_increase_in_failures": failures[protocol.candidate] <= failures[protocol.baseline],
    }
    return {
        "protocol_hash": protocol_hash, "cases": len(expected),
        "families": len(cluster_deltas), "macro_delta": effect,
        "cluster_bootstrap_ci95": [low, high],
        "category_deltas": {k: {"cases": len(v), "case_mean_delta": mean(v)} for k, v in sorted(slices.items())},
        "costs": costs, "cost_ratio": ratio, "failures": failures,
        "checks": checks, "review_status": "eligible_for_human_review" if all(checks.values()) else "review_blocked",
        "result_hash": digest([observed[k] for k in sorted(observed)]),
        "warning": "No automatic promotion; intervals may be unstable with few families.",
    }
