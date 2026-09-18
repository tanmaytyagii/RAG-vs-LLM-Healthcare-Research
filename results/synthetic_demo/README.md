# ⚠️ SYNTHETIC DEMO ARTIFACTS — NOT EXPERIMENTAL RESULTS

**Every file in this directory is synthetic. None of it is evidence for any claim in the
paper. Do not cite, plot, quote, or otherwise interpret these files as empirical findings.**

## What these files actually are

These artifacts were committed in `2a67a45` ("Added complete healthcare RAG research
project") under `results/`, where they were presented as experimental output. They are not.
They were produced by placeholder data, not by running a model:

- `metrics.csv` — 10 rows whose `answer` column contains the literal strings
  `"sample llm answer text here for testing diversity metrics"` and
  `"sample rag answer text grounded in source 1 for testing"`. The accompanying
  scores are arbitrary floating-point values, not measurements of those strings.
- `comparison_report.md` — generated from `metrics.csv` above, so every number in it is
  an aggregate of placeholder values.
- `evaluation_report.md` — same origin.
- `plots/*.png` — four bar charts rendered from `metrics.csv` above.

## Why they were kept rather than deleted

They are retained for exactly two reasons:

1. **Schema reference.** They document the historical column layout of `metrics.csv`, which
   is useful when reading the git history.
2. **Audit trail.** Deleting them outright would remove the evidence that the repository
   once presented synthetic data as results. The honest remedy is disclosure, not erasure.

## What replaced them

`results/` is now empty of committed results by design. Real runs write to run-isolated
directories, `results/runs/<run_id>/`, each carrying a `manifest.json` that records the
git commit, model, seed, dataset and package versions that produced it. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md).

**No real experimental run has been committed to this repository yet.** Producing one
requires an inference backend; see "Remaining Limitations" in
[`docs/REPOSITORY_AUDIT.md`](../../docs/REPOSITORY_AUDIT.md).
