"""Human-labeled judge calibration with stratified, interpretable statistics."""
from collections import defaultdict
from statistics import mean
import math
from .audit import _string, _probability


def _wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0., center - half), min(1., center + half)]


def _summary(rows, threshold, bins):
    tp = tn = fp = fn = 0
    buckets = [[] for _ in range(bins)]
    for r in rows:
        p, y = r["confidence"], r["label"]
        pred = p >= threshold
        tp += pred and y
        tn += not pred and not y
        fp += pred and not y
        fn += not pred and y
        buckets[min(bins - 1, int(p * bins))].append((p, y))
    n = len(rows)
    reliability = []
    ece = 0.
    for i, values in enumerate(buckets):
        if not values:
            continue
        p = mean(v[0] for v in values)
        observed = mean(v[1] for v in values)
        ece += len(values) / n * abs(p - observed)
        reliability.append({"bin": i, "count": len(values),
                            "mean_confidence": p, "observed_rate": observed})
    return {
        "count": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / n,
        "recall": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "accuracy_wilson95": _wilson(tp + tn, n),
        "brier": mean((r["confidence"] - r["label"]) ** 2 for r in rows),
        "ece": ece, "reliability": reliability,
    }


def calibration_report(records, *, threshold=.5, bins=10):
    """Each row is a unique human-verified case/judge pair.

    Confidence is the judge's reported probability of a positive label. No
    automatic judge weighting, retraining or model promotion is performed.
    """
    _probability(threshold, "threshold")
    if type(bins) is not int or not 2 <= bins <= 100:
        raise ValueError("bins must be between 2 and 100")
    by_judge = defaultdict(list)
    by_slice = defaultdict(list)
    seen = set()
    labels = {}
    for row in records:
        case = _string(row["case_id"], "case_id")
        judge = _string(row["judge_id"], "judge_id")
        category = _string(row["category"], "category")
        _string(row["reviewer"], "reviewer")
        _probability(row["confidence"], "confidence")
        if type(row["label"]) is not bool:
            raise ValueError("labels must be boolean")
        key = (case, judge)
        if key in seen:
            raise ValueError("duplicate judge-case pair")
        seen.add(key)
        label = (category, row["label"])
        if labels.setdefault(case, label) != label:
            raise ValueError("inconsistent expert label or category")
        by_judge[judge].append(row)
        by_slice[(judge, category)].append(row)
    if not seen:
        raise ValueError("no calibration records")
    return {
        "threshold": threshold, "bins": bins, "cases": len(labels),
        "judges": {k: _summary(v, threshold, bins) for k, v in sorted(by_judge.items())},
        "slices": [{"judge_id": j, "category": c, **_summary(v, threshold, bins)}
                   for (j, c), v in sorted(by_slice.items())],
        "warning": "Wilson intervals assume independent cases; ECE depends on binning.",
    }
