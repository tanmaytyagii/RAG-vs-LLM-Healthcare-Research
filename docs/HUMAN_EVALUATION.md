# Human evaluation

Define an annotation rubric and assign independent annotator IDs before review. Expert qualification is required for clinical safety evaluation.

Export complete pairs from a rights-cleared run using `python -m annotations export results/runs/RUN_ID /path/to/export --seed 42 --limit 20`. This requires saved scoring inputs. Share only `blinded.json` with reviewers. Keep `private_key.json` with the analyst. Citation style and other content can still reveal the arm.

Assign stable IDs to required gold facts and atomic claims. For facts use supported, missing, contradicted, or unassessable. For claims use supported, unsupported, contradicted, or unassessable. Assess against independent evidence for correctness and against actual prompt passages for RAG faithfulness in distinct passes.

An annotation JSON object includes `schema_version: 1`, a `revision`, and an `annotations` list. Each row contains `blind_id`, `annotator_id`, and `facts` and `claims` maps. Add `adjudicated: true` to a final adjudication row. Run `python -m annotations score labels.json /path/to/export/private_key.json`. The result includes pairwise Cohen's kappa on matched rubric units, disagreement counts, and adjudicated metrics.

Synthetic training example. If an invented exhibit is labeled as opening Tuesday and a response says Thursday, the fact is contradicted. An unmentioned ticket price is unsupported if the rubric evidence is silent.

For judge calibration, freeze the judge and rubric, compare its scores with independently adjudicated examples using run/question/arm IDs, and record score coverage and systematic errors. Predeclare calibration criteria and use a held-out formal evaluation set. No completed human annotations or validated judge are supplied.

Optional question-level `correctness` accepts [0,1]. To score citations, populate `citation_claims` with stable claim IDs, a boolean `required` flag and a map from citation ID to supports, unsupported or unassessable. Support is the supported fraction of assessable alignments. Completeness is the fraction of claims requiring citations with at least one supporting alignment.

To compare a frozen judge against adjudicated question correctness, save the output of `python -m annotations score` as local JSON. Run `python -m annotations calibrate human_report.json results/runs/RUN_ID/judge_records.jsonl`. It returns matched counts, judge coverage, mean absolute error and mean signed error. This descriptive check is one part of calibration. The project supplies no calibration results.
