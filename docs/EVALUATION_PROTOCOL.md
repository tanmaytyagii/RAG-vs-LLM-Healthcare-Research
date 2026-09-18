# Evaluation Protocol

This document defines exactly what is compared, what differs between the two arms, and
what is measured. It is the authoritative description; where code and this document
disagree, that is a bug in one of them.

## The comparison in one sentence

Two systems answer the **same questions** using the **same backbone model** and the
**same prompting style**; the RAG arm additionally receives retrieved context in its
prompt, and both answers are then scored by **identical code against identical evidence**.

## The two arms

| Stage | Baseline LLM arm | RAG arm |
|---|---|---|
| Input | question | question |
| Retrieval before generation | **none** | top-`k` chunks (`RETRIEVAL_TOP_K`, default 4) |
| Prompt | `LLM_SYSTEM_PROMPT` + question | `RAG_SYSTEM_PROMPT` + context + question |
| Model | `MODEL_CONFIG` backbone | **the same** `MODEL_CONFIG` backbone |
| Decoding parameters | identical | identical |
| Evaluation evidence | top-`m` chunks (`EVIDENCE_TOP_K`, default 8) | **the same** top-`m` chunks |
| Scoring code | `evaluation.score_answer` | **the same** `evaluation.score_answer` |

Retrieval is therefore the only experimental variable at generation time. Evaluation is
identical for both arms.

## Execution order

Implemented in `harness.run_paired_experiment`. For each question:

```
                      ┌──────────────────────────────┐
  question ─────────► │ 1. retrieve EVALUATION       │
                      │    evidence (m = 8 chunks)   │
                      └──────────────┬───────────────┘
                                     │  (used only for scoring —
                                     │   never enters the baseline prompt)
        ┌────────────────────────────┴────────────────────────────┐
        │                                                         │
        ▼                                                         ▼
┌────────────────────┐                             ┌──────────────────────────┐
│ 2. BASELINE ARM    │                             │ 3. RAG ARM               │
│    question → LLM  │                             │    question → retrieve   │
│    (no context)    │                             │    (k = 4) → inject →LLM │
└─────────┬──────────┘                             └────────────┬─────────────┘
          │ answer_LLM                                          │ answer_RAG
          └──────────────────────┬──────────────────────────────┘
                                 ▼
                 ┌───────────────────────────────────┐
                 │ 4. score_answer(...) — ONE code   │
                 │    path, SAME evidence, no        │
                 │    branching on `system`          │
                 └───────────────────┬───────────────┘
                                     ▼
                     paired per-question scores → statistics
```

Step 4 is the important one. `evaluation.score_answer` takes `system` only to label the
output row; no metric computation reads it. `tests/test_evaluation.py::TestFairBaselineTreatment`
asserts that identical inputs produce identical scores for both labels.

## What this fixes

The pre-audit implementation had two properties that decided the result in advance.

**1. The baseline's grounding score was assigned, not measured.** `evaluate_llm_response`
contained:

```python
faithfulness = 0.0  # no context exists for the no-retrieval baseline
```

and hallucination rate was computed as `1 - faithfulness`. The baseline therefore scored
0.0 grounding and 1.0 hallucination before generating a single token. The RAG arm could
not lose this comparison, because the baseline was not in it.

The reasoning behind the old line — "the baseline has no context, so there is nothing to
be faithful to" — confuses the *generation* condition with the *evaluation* condition.
Grounding asks whether an answer's claims are supported by the evidence. That question is
perfectly well-posed for an answer produced without seeing the evidence; it is, in fact,
the more interesting version of the question. A baseline that states what the guidelines
state from parametric memory *is* grounded, and the harness must be able to say so.

**2. Missing ground truth produced the paper's own numbers.** Factual accuracy defaulted
to `0.72` (LLM) and `0.88` (RAG) when no reference answer was passed. Those are the
paper's headline values. See [`REPOSITORY_AUDIT.md`](REPOSITORY_AUDIT.md).

## Known confound: evidence overlap

**The RAG arm has a structural advantage on grounding metrics that this design reduces
but does not eliminate.** Both pools come from the same retriever over the same index,
ranked by the same similarity, so the evaluation pool is simply a deeper slice of that
ranking and the generation context is a **strict subset** of it. With the defaults, all 4
chunks the RAG arm saw sit inside the 8 chunks both arms are scored against; the baseline
saw none of them. Text copied from the prompt therefore scores as grounded.

Stated precisely: **100% of the RAG arm's prompt content is inside the evidence pool, and
it is half that pool.** Only the remaining 4 chunks were withheld from both arms.

Mitigations in place:

- The evaluation pool is wider than the generation context (`EVIDENCE_TOP_K` >
  `RETRIEVAL_TOP_K`), so at least some scored evidence was never shown to either arm.
- `evidence_grounding_proxy` is named as a proxy and is explicitly **not** reported as
  faithfulness or as a hallucination rate.
- Reference-based metrics (`lexical_overlap_proxy`) and judge metrics are unaffected by
  this confound, because they score against ground truth, not against retrieved text.

**The honest reading: a RAG advantage on `evidence_grounding_proxy` alone is weak
evidence.** An advantage on reference-based or judge metrics is the stronger claim. This
limitation is stated in the README and must be stated in any paper text that cites
grounding numbers from this repository.

Fully removing the confound requires evaluation evidence from a source disjoint from the
retriever — for example expert-annotated supporting passages, as in BioASQ. That is
recorded as future work, not silently assumed away.

## Missing data

No metric is imputed. If an input is absent the metric is `None`, serialized as an empty
CSV cell and `null` in JSON:

| Situation | Consequence |
|---|---|
| No reference answer | `lexical_overlap_proxy` is `None` |
| No evidence retrieved | `evidence_grounding_proxy`, `ungrounded_token_ratio` are `None` |
| No retrieval performed (baseline) | `retrieval_precision`, `retrieval_recall` are `None` |
| Judge disabled or unreachable | all four `judge_*` metrics are `None` |
| Generation failed | **no row at all**; the failure is recorded in the outcome |

Aggregates report an `n` alongside every mean, so a mean over 3 of 50 questions is
visibly different from a mean over 50 of 50. `strict=True` converts missing inputs into a
raised `MissingEvaluationInput` for runs that must be complete or fail.

## Pairing and statistics

Because both arms answer the same questions, all comparisons are **paired** on
`question_id`. A question contributes to a metric's analysis only when both arms produced
a value for it; incomplete pairs are dropped and counted, never imputed.

For each metric `stats_analysis` reports a paired bootstrap 95% CI, a Wilcoxon
signed-rank test, Cohen's *d_z*, and the matched-pairs rank-biserial correlation. See
[`METRICS.md`](METRICS.md) for definitions and
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the seeding rules.

Results from fewer than 20 valid pairs are flagged `underpowered`. The bundled 10-question
starter set always trips this flag, by design.
