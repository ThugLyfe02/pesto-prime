# Wave 2: Evidence integrity and benchmark reliability

Prime adds independent data-validation tools rather than another model or an autonomous executor. These are offline Python APIs and CLI operations; all example data are synthetic.

## Contamination screening

```sh
python -m pesto_prime audit examples/audit.json
```

Unicode normalized word shingles and an inverted index identify exact lexical Jaccard overlaps across SFT, RL and test partitions. A positive threshold ensures that any matching pair has at least one common shingle. The report includes detected family splits even without textual overlap, an input fingerprint, candidate comparisons, and explicit completeness. Candidate-budget exhaustion returns incomplete, not clear. It does not prove semantic novelty or absence of memorized content.

## Judge calibration

```sh
python -m pesto_prime calibrate examples/calibration.json
```

Compare reported judge confidence against fixed expert labels using Brier score, binned ECE, recall, specificity, precision, reliability bins, and accuracy intervals. Report categories separately; duplicate case/judge pairs and inconsistent human labels are rejected. Collect labels independently and blind reviewers to system identity. Wilson intervals are descriptive and assume independent cases; correlated cases require clustered analysis.

## Preregistered benchmark

Use the Protocol API or `benchmark` command with a JSON object containing protocol and results. A protocol locks case IDs, family and category metadata, fixture identities, evaluator identity, named comparison arms, minimum effect, cost ceiling, bootstrap seed and count. Each result binds that protocol and fixture, identifies its artifact, includes a score in [0,1], cost in a consistent unit, and an ok or failed status. Failed cases must score zero and stay in the denominator. All registered cases and both arms must be present. The report computes family-macro paired deltas, a cluster-bootstrap interval, category slices, cost ratio, and failure counts. Checks assess eligibility for human review, never automatic promotion.

Artifact and reviewer fields are declared identities; external checks must verify that they correspond to actual artifacts and experts. A protocol hash must be independently timestamped/published **before** results are observed to establish preregistration. The small synthetic fixtures are software checks only.

## Future research

1. Quantify overlap detector recall against expert-labeled paraphrases; never consider lexical clear equivalent to leak-free.
2. Measure independent inter-rater agreement and judge calibration on new, licensed benign ML cases.
3. Compare alternative data construction recipes on preregistered benchmarks using matched cost, multiple independent families and complete failure reporting.
