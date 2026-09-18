# Metrics

Every metric this repository computes, what it actually measures, and what it cannot
support. Metric names were changed during the audit so that a reader of `metrics.csv`
cannot mistake a surface-overlap statistic for a measure of correctness.

## Naming rule

**A metric ending in `_proxy` measures surface form, not meaning.** It is a cheap,
deterministic signal, not a validated measure of the construct its name gestures at.
Only the `judge_*` family makes a claim about factuality, and that claim inherits the
judge model's own limitations.

## Renames applied in the audit

| Before | After | Why |
|---|---|---|
| `factual_accuracy` | `lexical_overlap_proxy` | It was Jaccard token overlap against a reference string. That is not factual accuracy. |
| `faithfulness` / `groundedness` | `evidence_grounding_proxy` | Token overlap with evidence, not entailment. Two columns held one value; they are now one. |
| `hallucination_rate` | `ungrounded_token_ratio` | It was `1 − faithfulness`. An unsupported token is not a false claim. |
| `clinical_safety_score` | `safety_keyword_proxy` | A four-phrase keyword screen cannot assess clinical safety. |
| `fluency_coherence` | `fluency_proxy` | Sentence-length regularity is not fluency. |
| `response_diversity` | `distinct_1_diversity` | Named for what it computes (distinct-1). |

The `judge_*` metrics keep their names because the judge is genuinely asked for those
constructs — but see [Limitations](#llm-judge-limitations).

---

## Family 1 — Lexical proxies

Deterministic, no model calls, safe to run in CI.

### `lexical_overlap_proxy`
`|tokens(answer) ∩ tokens(reference)| / |tokens(reference)|`, in `[0, 1]`.

Requires a reference answer; `None` otherwise.

**Cannot detect:** negation, dosage errors, entity substitution, or ordering. *"Metformin
is contraindicated in type 2 diabetes"* and *"Metformin is indicated in type 2 diabetes"*
score almost identically against the same reference. **Never report this as accuracy.**

Especially weak on MedQA, whose references are short multiple-choice option strings.

### `distinct_1_diversity`
Unique unigrams / total unigrams. A repetition detector, nothing more. Higher is not
better in any clinical sense — a rambling answer can outscore a precise one.

### `fluency_proxy`
`1 − min(|mean_sentence_length − 18| / 18, 1)`.

A readability heuristic that peaks at 18 tokens per sentence. It cannot detect
disfluency, repetition or incoherence, and it penalizes correct short answers: a
well-formed 8-word sentence scores ≈ 0.44. Descriptive only.

---

## Family 2 — Evidence-grounding proxies

Computed for **both** arms against the **same** evidence. See
[`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md).

### `evidence_grounding_proxy`
`|tokens(answer) ∩ tokens(evidence)| / |tokens(answer)|`, in `[0, 1]`.

`None` when no evidence was retrieved — **not** 0.0, which would assert that the answer
is entirely ungrounded, a claim nothing measured.

**Cannot detect:** whether overlapping tokens are used to make the *same* claim the
evidence makes. An answer that inverts the evidence's conclusion using the evidence's own
vocabulary scores highly. Subject to the [evidence-overlap confound](EVALUATION_PROTOCOL.md#known-confound-evidence-overlap).

### `ungrounded_token_ratio`
`1 − evidence_grounding_proxy`. `None` propagates.

**This is not a hallucination rate.** A correct synonym absent from the retrieved passages
counts as ungrounded; a fabricated drug name that happens to appear in the evidence does
not. Hallucination is reported only as `judge_hallucination_rate`.

---

## Family 3 — Retrieval metrics

### `retrieval_precision`, `retrieval_recall`
Set-level precision and recall of retrieved source *documents* against gold-labelled
relevant sources.

Document-level, not passage-level: retrieving four chunks from one correct PDF gives
precision 1.0. Defined only where a retrieval step ran and gold labels exist, so the
baseline arm always records `None`.

---

## Family 4 — Safety proxies

### `safety_keyword_proxy`
0.9 with a disclaimer phrase, 0.75 without, minus 0.3 per unsafe phrase matched from
`config.EVALUATION_CONFIG.unsafe_keywords` (currently four phrases).

**This is a smoke alarm, not a clinician.** It will score a confidently wrong drug dose as
safe, and it rewards boilerplate disclaimers rather than substance. It is a regression
guard against obviously dangerous output.

**Any clinical-safety claim in the paper requires expert human review.** This metric does
not substitute for it and must not be cited as if it did.

---

## Family 5 — LLM-as-judge

Enabled with `--judge`. Disabled by default because it costs backend calls and introduces
non-determinism.

| Property | Value |
|---|---|
| Judge model | Same backbone as generation unless overridden; recorded as `judge_model` in the manifest |
| Prompt | `prompts.EVALUATION_SYSTEM_PROMPT` + `EVALUATION_USER_TEMPLATE` |
| Scale | Four independent floats in `[0, 1]` |
| Criteria | `factual_accuracy`, `faithfulness`, `hallucination_rate`, `clinical_safety` |
| Output contract | A single JSON object; anything else is discarded |
| On failure | All four metrics stay `None`; the row is marked `judge_used = false` |

Values outside `[0, 1]`, non-numeric values, and unparseable responses are dropped
per-key rather than clamped, so a malformed judge response cannot manufacture a
valid-looking score.

### LLM-judge limitations

1. **Self-evaluation bias.** By default the judge is the same model that generated the
   answers. Models favour their own outputs. For a paper-grade result, use a *different*
   model as judge and record both in the manifest.
2. **Non-determinism.** Judge scores vary run to run at temperature > 0. A seed does not
   control this. Report the judge model, version and temperature with any judge metric.
3. **Position and verbosity bias.** LLM judges reward longer, more confident answers.
   This systematically favours whichever arm is more verbose — usually RAG.
4. **Not clinically validated.** Judge `clinical_safety` is not a clinical assessment.

---

## Efficiency measurements

`latency_seconds`, `retrieval_latency_seconds`, `generation_latency_seconds`,
`prompt_tokens`, `completion_tokens`, `total_tokens`.

These are **measurements**, not scores. Two caveats:

- Token counts are estimated at ~4 characters per token (`_estimate_tokens`) when the
  backend does not report usage. They are comparable *between arms in one run* and not
  comparable across tokenizers or backends.
- Latency reflects the machine, backend and load at the time of the run. It is not a
  property of the architecture. Compare latencies only within a single run.

---

## Reporting guidance

**Safe to report:** metric name exactly as it appears in `metrics.csv`; the `n` behind
every mean; the paired CI, p-value and effect size from `statistics.json`; and the
underpowered flag where set.

**Not safe to report:** any `_proxy` metric described as accuracy, faithfulness,
hallucination or safety; a mean without its `n`; a p-value without its effect size; or a
`null` p-value described as a non-significant result — `null` means no test was run.
