import json
import unittest
from pathlib import Path
from pesto_prime.core import PaperGraph, Node, compile_cuts, materialize, Cut, compile_records
from pesto_prime.corpus import manifest, split_corpus
from pesto_prime.evaluation import Criterion, panel_score, audit_triplet, paired_report
from pesto_prime.ledger import Outcome, append, verify


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path("examples/graph.json").read_text())
        self.g = PaperGraph.from_dict(self.data)

    def test_deterministic(self):
        self.data["nodes"].reverse()
        other = PaperGraph.from_dict(self.data)
        self.assertEqual(self.g.fingerprint, other.fingerprint)
        self.assertEqual(compile_cuts(self.g), compile_cuts(other))

    def test_cuts(self):
        cuts = compile_cuts(self.g)
        self.assertEqual({c.operation for c in cuts}, {
            "literature_to_gap", "gap_to_method", "method_to_experiments",
            "setup_to_results", "results_to_analysis"})
        for c in cuts:
            row = materialize(self.g, c)
            self.assertFalse(set(c.context) & set(c.evidence))
            self.assertEqual(row["id"], c.id)

    def test_cycle_missing_duplicate(self):
        for nodes in [
            [Node("a", "gap", "x", ("a",))],
            [Node("a", "gap", "x", ("unknown",))],
            [Node("a", "gap", "x"), Node("a", "gap", "y")],
        ]:
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                PaperGraph("p", "s", nodes)

    def test_bulk_and_immutable_nodes(self):
        self.assertEqual(compile_records(self.g), tuple(materialize(self.g, c) for c in compile_cuts(self.g)))
        with self.assertRaises(TypeError):
            self.g.nodes["new"] = Node("new", "gap", "x")

    def test_reverse_leakage(self):
        g = PaperGraph("p", "s", [Node("g","gap","solution"),
                                   Node("p","prior_work","context", ("g",))])
        self.assertEqual(compile_cuts(g), ())

    def test_forged_cut(self):
        with self.assertRaises(ValueError):
            materialize(self.g, Cut("fake", ("p",), ("a",),
                                    self.g.paper_id, self.g.fingerprint))


class CorpusTests(unittest.TestCase):
    def test_families(self):
        records = [
            dict(paper_id="a", family_id="x", content_hash="a"),
            dict(paper_id="b", family_id="x", content_hash="b", holdout=True),
            dict(paper_id="c", family_id="y", content_hash="c", curated=True),
        ]
        self.assertEqual(split_corpus(iter(records)), {"a":"test","b":"test","c":"rl"})
        self.assertEqual(manifest(records), manifest(reversed(records)))

    def test_bad_partition_flag(self):
        with self.assertRaises(ValueError):
            split_corpus([dict(paper_id="a", family_id="x", content_hash="a", holdout="false")])

    def test_exact_leakage(self):
        with self.assertRaises(ValueError):
            split_corpus([
                dict(paper_id="a", family_id="x", content_hash="same", holdout=True),
                dict(paper_id="b", family_id="y", content_hash="same", curated=True),
            ])


class EvaluationTests(unittest.TestCase):
    def test_disagreement(self):
        cs = [Criterion("a","a",("x",)), Criterion("b","b",("x",))]
        r = panel_score(cs, {"j1":{"a":True,"b":True}, "j2":{"a":True,"b":False}}, ["x"])
        self.assertEqual(r["coverage"], .5)
        self.assertEqual(r["raw_reward"], .75)
        self.assertEqual(r["lower_bound"], .5)
        self.assertEqual(r["upper_bound"], 1)

    def test_unsupported_criterion(self):
        with self.assertRaises(ValueError):
            panel_score([Criterion("a","a",("missing",))], {"j1":{"a":True},"j2":{"a":True}}, ["x"])

    def test_no_coercion(self):
        with self.assertRaises(ValueError):
            panel_score([Criterion("a","a",("x",))], {"j1":{"a":1},"j2":{"a":True}}, ["x"])

    def test_triplet(self):
        self.assertTrue(audit_triplet(.8,.7,.1)["passed"])
        self.assertFalse(audit_triplet(.9,.7,0)["passed"])
        self.assertFalse(audit_triplet(.8,.8,.3)["passed"])

    def test_paired_cluster(self):
        rows = [dict(id="a",paper_id="p",baseline=.2,candidate=.4),
                dict(id="b",paper_id="q",baseline=.1,candidate=.3)]
        r = paired_report(rows)
        self.assertAlmostEqual(r["paper_macro_delta"], .2)
        self.assertEqual(r, paired_report(reversed(rows)))
        with self.assertRaises(ValueError):
            paired_report(rows + rows)


class LedgerTests(unittest.TestCase):
    def test_tampering_and_replay(self):
        o = Outcome("e","protocol","artifact",.4,.2,False,"reviewed")
        self.assertAlmostEqual(o.delta,.2)
        chain = append([], o)
        self.assertEqual(verify(chain), chain[0]["hash"])
        with self.assertRaises(ValueError):
            append(chain,o)
        chain[0]["outcome"]["candidate"] = .1
        with self.assertRaises(ValueError):
            verify(chain)


if __name__ == "__main__":
    unittest.main()
