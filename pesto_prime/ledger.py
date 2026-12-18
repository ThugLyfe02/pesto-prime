"""Tamper-evident, human-reviewed research outcome records (no execution)."""
from dataclasses import dataclass, asdict
import math
from .core import digest


@dataclass(frozen=True)
class Outcome:
    experiment_id: str
    protocol_hash: str
    artifact_hash: str
    baseline: float
    candidate: float
    higher_is_better: bool
    review: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in
               (self.experiment_id, self.protocol_hash, self.artifact_hash, self.review)):
            raise ValueError("missing outcome provenance or review")
        if not all(math.isfinite(x) for x in (self.baseline, self.candidate)):
            raise ValueError("nonfinite outcome")
        if type(self.higher_is_better) is not bool:
            raise ValueError("direction must be boolean")

    @property
    def delta(self):
        return (self.candidate - self.baseline) * (1 if self.higher_is_better else -1)


def append(entries, outcome):
    """Create a new immutable-by-convention chain; caller persists it."""
    verify(entries)
    if any(e["outcome"]["experiment_id"] == outcome.experiment_id for e in entries):
        raise ValueError("experiment ID already exists")
    payload = {"prior": entries[-1]["hash"] if entries else "genesis",
               "outcome": asdict(outcome)}
    return [*entries, {**payload, "hash": digest(payload)}]


def verify(entries):
    previous = "genesis"
    seen = set()
    for row in entries:
        if set(row) != {"prior", "outcome", "hash"}:
            raise ValueError("unexpected ledger fields")
        outcome = Outcome(**row["outcome"])
        if row["prior"] != previous or row["hash"] != digest(
            {"prior": previous, "outcome": row["outcome"]}
        ) or outcome.experiment_id in seen:
            raise ValueError("inconsistent ledger")
        previous = row["hash"]
        seen.add(outcome.experiment_id)
    return previous
