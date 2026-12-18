import itertools
import random
import unittest
from pesto_prime.audit import Passage, AuditPolicy, audit_passages, normalize, shingles
from pesto_prime.calibration import calibration_report
from pesto_prime.protocol import Case, Protocol, review_benchmark


class ContaminationTests(unittest.TestCase):
    def test_unicode_overlap(self):
        rows = [Passage("a", "A", "sft", "Histogram Ａ estimates quantiles"),
                Passage("b", "B", "test", "histogram a estimates QUANTILES")]
        report = audit_passages(rows)
        self.assertEqual(report["status"], "review_required")
        self.assertTrue(report["overlap_matches"][0]["normalized_exact"])
        self.assertEqual(report, audit_passages(reversed(rows)))

    def test_family_violation_without_overlap(self):
        rows = [Passage("a", "A", "rl", "unique first"),
                Passage("b", "A", "test", "distinct second")]
        result = audit_passages(rows)
        self.assertEqual(result["family_violations"], ["A"])
        self.assertEqual(result["status"], "review_required")

    def test_budget_fail_closed(self):
        rows = [Passage(str(i), str(i), "test" if i == 3 else "sft",
                        "common exact phrase shared") for i in range(4)]
        report = audit_passages(rows, AuditPolicy(max_candidates=2))
        self.assertFalse(report["complete"])
        self.assertEqual(report["status"], "incomplete")

    def test_index_matches_bruteforce(self):
        rng = random.Random(9)
        rows = [Passage(f"{i:02}", str(i), "test" if i % 2 else "sft",
                        " ".join(rng.choices("a b c d".split(), k=8))) for i in range(25)]
        policy = AuditPolicy(width=2, threshold=.2)
        observed = audit_passages(rows, policy)
        found = {(m["left"], m["right"]) for m in observed["overlap_matches"]}
        expected = set()
        for a, b in itertools.combinations(rows, 2):
            x, y = (shingles(normalize(p.text), policy.width) for p in (a, b))
            if a.split != b.split and len(x & y) / len(x | y) >= policy.threshold:
                expected.add((a.id, b.id))
        self.assertEqual(found, expected)

    def test_empty_and_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            audit_passages([])
        p = Passage("a", "A", "sft", "valid")
        with self.assertRaises(ValueError):
            audit_passages([p, p])

    def test_disjoint_index_skips_comparisons(self):
        rows = [Passage(str(i), str(i), "test" if i % 2 else "sft", f"unique{i}") for i in range(100)]
        report = audit_passages(rows)
        self.assertEqual(report["candidate_pairs_checked"], 0)
        self.assertEqual(report["status"], "clear")


class CalibrationTests(unittest.TestCase):
    def row(self, case, confidence, label, judge="j"):
        return dict(case_id=case, confidence=confidence, label=label,
                    judge_id=judge, category="estimation", reviewer="expert")

    def test_perfect_and_inverted(self):
        rows = [self.row("a", 1, True), self.row("b", 0, False),
                self.row("a", 0, True, "k"), self.row("b", 1, False, "k")]
        report = calibration_report(rows)
        self.assertEqual(report["judges"]["j"]["brier"], 0)
        self.assertEqual(report["judges"]["k"]["brier"], 1)
        self.assertEqual(report["judges"]["k"]["specificity"], 0)
        self.assertEqual(report["cases"], 2)

    def test_probability_boundary(self):
        result = calibration_report([self.row("a", 1, True)], bins=4)
        self.assertEqual(result["judges"]["j"]["reliability"][0]["bin"], 3)
        self.assertIsNone(result["judges"]["j"]["specificity"])

    def test_invalid_or_inconsistent(self):
        for rows in [[self.row("a", float("nan"), True)],
                     [self.row("a", .5, 1)],
                     [self.row("a", .5, True)] * 2,
                     [self.row("a", .5, True), self.row("a", .5, False, "k")]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                calibration_report(rows)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.p = Protocol("synthetic", (Case("a","A","estimation","a1"),
                          Case("b","B","estimation","b1")), "eval", "old", "new")
        self.rows = []
        for case in self.p.cases:
            for arm, score in [("old", .4), ("new", .7)]:
                self.rows.append(dict(case_id=case.id, arm=arm, score=score,
                    status="ok", evaluator_hash="eval", protocol_hash=self.p.fingerprint,
                    fixture_hash=case.fixture_hash, artifact_hash="artifact", cost=1))

    def test_paired_review(self):
        r = review_benchmark(self.p, self.rows)
        self.assertAlmostEqual(r["macro_delta"], .3)
        self.assertEqual(r["review_status"], "eligible_for_human_review")
        self.assertEqual(r, review_benchmark(self.p, reversed(self.rows)))

    def test_missing_duplicate_evaluator(self):
        for rows in [self.rows[:-1], self.rows + self.rows[:1],
                     [{**self.rows[0], "evaluator_hash":"different"}, *self.rows[1:]]]:
            with self.assertRaises(ValueError):
                review_benchmark(self.p, rows)

    def test_expensive_candidate_blocked(self):
        rows = [{**r, "cost": 4 if r["arm"] == "new" else 1} for r in self.rows]
        self.assertEqual(review_benchmark(self.p, rows)["review_status"], "review_blocked")

    def test_failed_result_retained(self):
        rows = [{**r, "status": "failed", "score": 0} if
                r["arm"] == "new" and r["case_id"] == "a" else r for r in self.rows]
        result = review_benchmark(self.p, rows)
        self.assertEqual(result["failures"]["new"], 1)
        self.assertEqual(result["review_status"], "review_blocked")

    def test_protocol_hash_order_and_changes(self):
        from dataclasses import replace
        self.assertEqual(self.p.fingerprint, replace(self.p, cases=self.p.cases[::-1]).fingerprint)
        self.assertNotEqual(self.p.fingerprint, replace(self.p, minimum_effect=.1).fingerprint)

    def test_failed_positive_score_rejected(self):
        self.rows[0]["status"] = "failed"
        with self.assertRaises(ValueError):
            review_benchmark(self.p, self.rows)


if __name__ == "__main__":
    unittest.main()
