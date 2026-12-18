# Research interpretation & verification plan

Source: Qu et al. (2026), Training LLMs to Guide Research by Studying AI Research Papers, arXiv:2612.15445v1; [project](https://cohenqu.github.io/pesto.github.io/) and [website source](https://github.com/CohenQU/pesto.github.io).

## Scope and fidelity

The upstream publication uses a scientific-document dependency DAG, cuts chosen according to research roles, naturalized QA, criterion-level judges, and separate SFT/RL paper sets. It evaluates downstream research guidance separately from code implementation. The public website is static and lists data and graph exploration resources as forthcoming at review time. No upstream trainer was available in that source. Prime's compiler independently implements a subset/approximation of these ideas with stricter graph leakage checks, not a claim of bit-for-bit reproduction.

The paper cautions against excessive reliance on surrogate reward, illustrates that a rubric can misgrade valid alternatives and invalid controls, and observes that outcome-based feedback is much more costly. Our first priority is therefore trustworthy dataset construction and measurement.

## Prime differentiators

| Component | Present | Limitation |
|---|---|---|
| Graph compiler | Validated DAG, deterministic cuts and fingerprints, context/answer separation | Requires correct supplied annotations; lexical overlap and latent semantic leakage not automatically detected |
| Corpus manifest | Family-level split, curated RL routing, holdout priority, exact hash leakage check | Requires trusted family IDs/hashes and external semantic deduplication |
| Panel evaluation | Strict boolean grades, provenance, disagreement intervals and coverage | Judge independence and factual correctness require separate validation |
| Rubric calibration | Reference/alternative/invalid controls with explicit thresholds | Human reviewers must establish actual validity of the control answers |
| Paired evaluation | Reproducible paper-cluster bootstrap | Small samples can yield unstable intervals; no significance claim from fixtures |
| Outcome ledger | Negative outcomes retained and hash chain checked | No signing or independent trusted timestamp; pin head externally |

## Experimental roadmap (not yet implemented)

1. Obtain licensed upstream datasets and metadata, if released; document terms and checksums. Evaluate model-independent graph annotation reliability.
2. Build an expert-labeled gold set of benign ML research cases; keep paper-family and temporal holdout immutable. Measure agreement, validity, exact and semantic overlap, and rubric calibration failure rates.
3. Compare deterministic rule-only cuts with reviewed graph variants; report graph extraction cost, error rates and downstream effect under matched annotation and compute budgets.
4. Compare simple retrieval and supervised baselines on the same blinded tasks before undertaking training. Require held-out comparison with unchanged evaluators and full reporting of failures.
5. For human-approved benign experiments, collect artifacts, repeat across seeds, include baseline uncertainty and compute cost. Investigate correlation between rubric scores and independently measured outcomes. No automated promotion or execution.
6. Publish a dataset card and reproducibility report; improvement claims require measured gains rather than design intent.

## Measurement discipline

Distinguish paper-reported results from locally reproduced results. The original's reported mean rubric score increased from 41.02% to 54.02%; this is a research target, not Prime performance. The original's large training intervention is not replicated in this repository. At launch, CI covers deterministic software behavior only.

Prospective release gates: no detected cross-partition overlap; acceptable blinded expert agreement; calibrated negative controls and alternative answers; paired evaluation with uncertainty; compute/cost accounting. Never change test data or metrics after inspecting candidate results.
