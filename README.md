# Pesto Prime

An independent, offline research-decision data toolkit inspired by [PESTO](https://arxiv.org/abs/2612.15445). Not affiliated with its authors. No trained checkpoint or upstream code is bundled.

## Run

Python 3.11+; no third-party runtime dependencies.

```sh
python -m unittest discover -s tests -v
python -m pesto_prime compile examples/graph.json
python -m pesto_prime split papers.json
python -m pesto_prime compare paired-results.json
```

- **compile** validates a supplied, semantically annotated paper DAG and emits deterministic context/evidence cuts with content hashes.
- **split** accepts a JSON array of paper_id, family_id, content_hash records; optional holdout and curated booleans. A family never crosses partitions. Exact cross-partition duplicates are errors.
- **compare** accepts matched records (id, paper_id, baseline, candidate), scores in [0,1]. Reports a paper-macro effect and clustered bootstrap interval.
- Python API: evidence-bound panel grading, rubric sanity triplets, outcome ledger with content-linked integrity checks.

See [research and validation notes](docs/RESEARCH.md).

This is a foundation for building and evaluating **benign research datasets**, not a model trainer or an autonomous executor. Graph annotation, semantic deduplication, model judgment and experiment review are external human-reviewed inputs. Do not treat rubric scores or synthetic fixtures as scientific results. The ledger is tamper-evident relative to a trusted head hash, not an authenticated storage system.

## Wave 2: Evidence integrity

```sh
python -m pesto_prime audit examples/audit.json
python -m pesto_prime calibrate examples/calibration.json
```

New offline tools: cross-partition lexical overlap screening, judge calibration against human-labeled cases, and a protocol-bound paired benchmark report with cost and failure accounting. See [Wave 2](docs/WAVE2.md) for interfaces, assumptions and limitations.
