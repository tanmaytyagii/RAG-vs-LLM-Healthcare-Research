# Repository Audit

**Audited commit:** `8364d88609bdf8bd5d8d5177abe14a500d6fb551`
**Scope:** full repository, ahead of the camera-ready for iSmartComp 2026.
**Standard applied:** *a reviewer should be able to inspect the code and determine exactly
where every reported number came from.*

The audit found three defects that, together, meant the repository's headline comparison
was decided by assignment rather than by measurement. Those are Critical-1 through
Critical-3. Everything else is ordinary engineering and documentation work.

---

## 1. Critical issues

### C-1. `results/` contained fabricated data presented as experimental findings

**Evidence.** `results/metrics.csv` held 10 rows whose `answer` column contained the
literal strings `sample llm answer text here for testing diversity metrics` and
`sample rag answer text grounded in source 1 for testing`. The attached scores
(`0.7398685661204493`, `0.9030230418745873`, …) are arbitrary floats, not measurements of
those strings — a scorer run on that text could not produce them.

`results/comparison_report.md`, `results/evaluation_report.md` and all four PNGs in
`results/plots/` were derived from that CSV. `README.md` presented the resulting table
under "Experimental Results" and stated the paper's trend was "reproduced empirically by
this repository's evaluation harness."

**Severity.** Highest. A reviewer opening that CSV finds placeholder text behind numbers
described as empirical, in a repository attached to a published paper.

**Resolution.** Moved to `results/synthetic_demo/` with a prominent
[README](../results/synthetic_demo/README.md) and a warning banner prepended to each
Markdown file. Retained rather than deleted, deliberately: deleting would erase the
evidence that this occurred, and the honest remedy is disclosure. `results/` now contains
no committed results, and a CI job fails the build if any appear.

### C-2. The paper's headline numbers were hardcoded as evaluation fallbacks

**Evidence.** `evaluation.py:254` and `evaluation.py:301`:

```python
# evaluate_llm_response
lexical_overlap_score(response.answer, reference_answer) if reference_answer else 0.72
# evaluate_rag_response
lexical_overlap_score(response.answer, reference_answer) if reference_answer else 0.88
```

0.72 and 0.88 are the paper's Table II factual-accuracy values for the LLM and RAG arms.
Whenever no reference answer was supplied, the harness returned the paper's own
conclusion. `app.py` called both functions without reference answers, so the Streamlit
dashboard displayed 0.72 vs 0.88 for every comparison regardless of what the models said.

**Severity.** Highest. This is a mechanism that reproduces a published result by
assignment.

**Resolution.** Removed. Metrics now return `None` when their input is absent. A
parametrized regression test asserts that no absent-input path can emit 0.72, 0.88, 0.27
or 0.09, and a CI job greps for the pattern's return.

### C-3. The baseline arm was assigned a losing score by definition

**Evidence.** `evaluation.py:245`:

```python
faithfulness = 0.0  # no context exists for the no-retrieval baseline
```

with hallucination rate computed as `1 - faithfulness`. The baseline therefore recorded
0.0 groundedness and 1.0 hallucination before generating a token. The committed report
duly showed `Faithfulness / Grounding | 0.000 | 0.844 | Δ +0.844 (baseline=0)`.

**Severity.** Highest. The RAG arm could not lose the grounding comparison, because the
baseline was never actually in it.

**Resolution.** Both arms are now scored by one function, `evaluation.score_answer`, which
does not branch on `system`, against the same evidence set retrieved once per question.
The baseline generates without seeing that evidence and is then scored against it — a
baseline answer that states what the evidence states now scores highly, as it should.
Tests assert that identical inputs yield identical scores across arms, and that a good
baseline answer can outscore a poor RAG answer.

The residual [evidence-overlap confound](EVALUATION_PROTOCOL.md#known-confound-evidence-overlap)
is documented rather than assumed away.

---

## 2. Scientific-methodology issues

| ID | Issue | Resolution |
|---|---|---|
| M-1 | Metric names overclaimed: Jaccard overlap was `factual_accuracy`; `1 − faithfulness` was `hallucination_rate`; a 4-phrase keyword screen was `clinical_safety_score` | Renamed to `lexical_overlap_proxy`, `ungrounded_token_ratio`, `safety_keyword_proxy` etc., grouped into five documented families ([METRICS.md](METRICS.md)) |
| M-2 | No statistical inference anywhere — point estimates only, no CIs, no tests, no effect sizes | New `stats_analysis.py`: paired bootstrap CIs, Wilcoxon signed-rank, Cohen's *d_z*, rank-biserial *r* |
| M-3 | No power analysis; n=10 presented without qualification | Results below 20 valid pairs are flagged `underpowered`; below 6 non-zero pairs no test is run at all |
| M-4 | `faithfulness` and `groundedness` were duplicate columns holding the same value | Collapsed into one metric |
| M-5 | `_relative_gain` flipped signs for "lower is better" metrics, so a 64.5% *reduction* in hallucination printed as `+64.5%` while a 33.8% *increase* in latency printed as `−33.8%` | `relative_change_pct` is always signed RAG-relative-to-LLM; direction is shown in a separate column |
| M-6 | Missing values were indistinguishable from measured zeros in aggregates | Aggregates carry an `n` per metric; `summary.json` reports `mean: null, n: 0` |
| M-7 | Judge responses were parsed loosely; out-of-range or non-numeric values could enter results | Values outside `[0,1]` or non-numeric are dropped per-key, and the row is marked unjudged |
| M-8 | No path to a benchmark-scale evaluation | `benchmarks.py` + `scripts/download_dataset.py` for PubMedQA, MedQA, BioASQ |

---

## 3. Reproducibility issues

| ID | Issue | Resolution |
|---|---|---|
| R-1 | `save_metrics_csv` appended to one shared `results/metrics.csv` on every call, silently mixing runs. **Observed during this audit:** running `python evaluation.py` once appended two smoke-test rows to the committed results file | Run-isolated `results/runs/<run_id>/`; writing twice to one run id raises; `tests/test_run_isolation.py` proves 10 sequential runs stay independent |
| R-2 | `config.random_seed = 42` was defined and never read | `provenance.seed_everything()` seeds `random`, `numpy`, `PYTHONHASHSEED` and `torch`; a test asserts it is actually applied |
| R-3 | No provenance: results recorded no model, version, commit, seed, corpus or package versions | `manifest.json` per run, with `null` for anything not recorded |
| R-4 | No corpus shipped and no way to obtain one — nothing could be reproduced end to end | `scripts/fetch_corpus.py` builds a licence-filtered PMC Open Access corpus with per-document SHA-256 and a `--verify` mode |
| R-5 | No one-command reproduction | `scripts/reproduce.py` and `make reproduce`, with preflight validation that fails loudly |
| R-6 | Charts written to a shared `results/plots/`, overwritten by whatever ran last | Charts are per-run and annotated with their `n` |
| R-7 | Determinism limits undocumented | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) states exactly what a seed does and does not control |

---

## 4. Engineering issues

| ID | Issue | Resolution |
|---|---|---|
| E-1 | No tests at all | 156 tests, no network or API keys required |
| E-2 | No CI | `.github/workflows/ci.yml`: lint, format, tests on Python 3.10–3.12, plus a research-integrity job |
| E-3 | Dependency pins did not resolve — `langchain==0.2.16` pinned against `langchain-community==0.2.16`, while the development machine had langchain 1.2.17 / community 0.4.1, with `faiss-cpu` and `langchain-huggingface` absent | `pyproject.toml` with version ranges and extras; **verified by a clean-venv install** |
| E-4 | `torch==2.4.0` was a mandatory dependency (~2.5 GB) although the default backend is an external Ollama server | Moved to the optional `[local]` extra |
| E-5 | `BaselineLLM._dispatch`, a private method, was called from `rag_pipeline.py` and `evaluation.py` | Public `generate()`; a test and a CI job forbid reintroducing the coupling |
| E-6 | Ingestion accepted only PDFs, so the text corpus the fetcher produces could not be indexed | `.txt` supported; `ingest_pdfs` kept as a deprecated alias |
| E-7 | No packaging, no Makefile, no Docker | `pyproject.toml`, `Makefile`, `Dockerfile` (see limitations) |
| E-8 | Notebook called functions that no longer exist | Rewritten against the harness |

---

## 5. Security issues

| ID | Issue | Resolution |
|---|---|---|
| S-1 | `app.py:114` built an upload path as `Path("/tmp") / uf.name` from an attacker-controlled filename. `pathlib` offers no protection: `Path("/tmp") / "/etc/passwd"` is `/etc/passwd`, and `"../../x"` escapes upward. Also POSIX-only, so broken on Windows | `file_utils.sanitize_filename` + `safe_join` + `temporary_upload_dir`; handles POSIX and Windows separators, absolute paths, null bytes, reserved device names and length caps. 20 regression tests including an end-to-end containment check |
| S-2 | Uploads were written to a predictable shared directory, allowing collision between concurrent sessions | `tempfile.mkdtemp` per ingestion, owner-only, removed on exit |
| S-3 | `.env` handling was sound; no credentials were found committed | No change needed — verified, not assumed |

---

## 6. Documentation and publication issues

| ID | Issue | Resolution |
|---|---|---|
| D-1 | README presented synthetic output as empirical results | Results section now states that no experimental run has been committed, and says exactly how to produce one |
| D-2 | Citation was `@article{tyagi2025evaluating, … school = {Bennett University}, year = {2025}}` — wrong type, wrong year, wrong venue field | `@inproceedings` for iSmartComp 2026, plus `CITATION.cff` |
| D-3 | No evaluation protocol documented, so the unfair baseline treatment was invisible | [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) |
| D-4 | No data or model card; dataset licences and limitations unstated | [DATA_CARD.md](DATA_CARD.md), [MODEL_CARD.md](MODEL_CARD.md) |
| D-5 | No metric definitions; names implied validated constructs | [METRICS.md](METRICS.md) |
| D-6 | No contribution, security or release documentation | `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, [RELEASE.md](RELEASE.md), issue and PR templates |

---

## 7. What was changed

**New modules:** `provenance.py` (run ids, seeding, manifests) · `stats_analysis.py`
(paired statistics) · `harness.py` (paired experiment runner) · `benchmarks.py` (dataset
loaders) · `file_utils.py` (upload safety).

**Rewritten:** `evaluation.py` (honest metrics, no fallbacks, one scoring path) ·
`visualize.py` (run-scoped, skips unmeasured metrics) · `app.py` (safe uploads, fair
scoring, run browser) · `notebooks/experiments.ipynb`.

**Modified:** `config.py` (run paths, `evidence_top_k`, seed wired up) · `llm_baseline.py`
(public `generate()`) · `rag_pipeline.py` (`retrieve_evidence()`, `.txt` ingestion,
public API) · `requirements.txt`.

**Added:** `pyproject.toml`, `Makefile`, `Dockerfile`, `.dockerignore`, `CITATION.cff`,
`scripts/check_integrity.py`,
`tests/` (156 tests), `.github/` (CI + templates), `scripts/` (3 CLIs), `docs/` (7 files).

**Quarantined:** `results/` → `results/synthetic_demo/`.

**Formatting:** `ruff format` was applied once across the repository as an explicit
mechanical step, so `ruff format --check` can gate CI. It reformatted 19 files and
changed no behaviour — the test suite passes identically before and after.

**Not changed:** `prompts.py` (import ordering only), `logging_utils.py`, `LICENSE`,
`data/healthcare_dataset.csv`. The overall architecture — flat modules, FAISS retrieval,
pluggable backends, Streamlit UI — was preserved.

**Nothing was committed.** The working tree holds all changes for review.

---

## 8. What cannot be reproduced yet, and why

**No experimental result has been produced, and none is claimed.** The repository now
contains the machinery to produce one and nothing that pretends one exists.

| Blocker | Why | What unblocks it |
|---|---|---|
| **No LLM backend** | No Ollama model was pulled and no `HF_TOKEN` was available in the audit environment. Generation could not run, so no answers exist to score | `ollama serve && ollama pull llama3:8b-instruct`, then `python scripts/reproduce.py` |
| **Retrieval stack not installed** | `faiss-cpu` and `langchain-huggingface` were absent, so no index could be built | `pip install -e '.[core]'` |
| **Docker image unbuilt** | The Docker CLI was present but no daemon was running | `docker build -t healthcare-rag-research:1.0.0 .` |
| **`matplotlib` absent** | Chart generation could not be executed end to end; the code path is exercised only by import | `pip install -e '.[app]'` |
| **PubMedQA / MedQA not downloaded** | Loaders are implemented and unit-tested against fixtures, but the live download paths were not exercised | `python scripts/download_dataset.py --dataset pubmedqa` |
| **Starter set is underpowered** | 10 questions cannot support a statistical claim, whatever the backend | Run on PubMedQA or MedQA at n ≥ 200 |
| **Judge is self-evaluating** | The judge defaults to the generating model, which biases toward its own outputs | Configure a distinct judge model |

**Verified live in this audit:** the corpus fetcher (two CC-licensed PMC articles
downloaded, checksummed, and tamper-detection confirmed), clean-venv installation, the
full test suite, lint and format, and the reproduction script's preflight refusing to run
with a clear diagnostic.

---

## 8b. Second-pass forensic review

The upgrade above was re-audited independently, treating every claim as unverified. The
first-pass claims held — 17 of 17 reintroduced defects were caught by the test suite under
mutation testing, Wilcoxon matched SciPy exactly across five seeds including ties and
negative effects, and the bootstrap was confirmed genuinely paired. Three further defects
were found and fixed.

### F-1. The run manifest recorded module defaults, not the configuration used (HIGH)

`provenance.build_manifest` read `config.MODEL_CONFIG`, `config.RETRIEVAL_CONFIG` and
friends directly. But `BaselineLLM(model_config=...)` and
`RAGPipeline(retrieval_config=...)` are supported public API, so a run using a custom
model recorded the default one. Demonstrated: a run configured with model
`CUSTOM-MODEL-XYZ`, temperature 0.99, `top_k=99`, `chunk_size=4321` produced a manifest
claiming `llama3:8b-instruct`, 0.2, 4 and 800.

This inverted the manifest's purpose. A manifest that confidently states the wrong model
is worse than one that records nothing, because it looks authoritative.

**Fixed.** `build_manifest` now accepts the live config objects; `ExperimentOutcome`
captures them from the running instances; `scripts/reproduce.py` passes them through. A
new `config_source` field records `"observed from live objects"` or `"module defaults"`,
so a reader can tell which fields were measured and which were assumed.

### F-2. The corpus manifest could misdescribe the corpus (HIGH)

`write_corpus` replaced `corpus_manifest.json` with only the current batch, while
ingestion globs every `.txt`/`.pdf` in the directory. Building a corpus incrementally —
the documented workflow — left the manifest describing a subset. Demonstrated: three
documents on disk, a manifest claiming one, and `--verify` reporting a clean `1/1
verified`. The `corpus_manifest_sha256` stamped into the run manifest therefore
misdescribed the corpus actually evaluated, and nothing detected it.

**Fixed.** The manifest now describes the whole directory: entries accumulate across
invocations, entries for deleted files are pruned, and files present but never fetched are
recorded as `untracked`. `--verify` fails on untracked documents.

### F-3. Duplicate question rows were silently collapsed in pairing (MEDIUM)

`stats_analysis.build_pairs` used `pivot_table(aggfunc="first")`, which keeps one value
per `(question_id, system)` and discards the rest without warning.
`evaluation.consolidate_runs()` stacks several runs, and the same `question_id` then
appears once per run — so pooling runs and calling `compare_all_metrics` would have
produced statistics computed from an arbitrary subset of the data.

**Fixed.** `build_pairs` refuses a frame with duplicate `(question_id, system)` rows and
names the runs involved. Pooling replicates now requires an explicit decision rather than
happening by accident.

### Also corrected

- `scripts/reproduce.py` contained `require_backend=not args.check or True`, which always
  evaluates to `True`. The behaviour was correct and intended — `--check` should probe the
  backend — but the expression was misleading; it now reads `require_backend=True` with a
  comment explaining why.
- The evidence-overlap confound was described as the RAG arm having seen "roughly half"
  the evaluation evidence. That understates it. Because both pools are slices of the same
  similarity ranking, the generation context is a **strict subset** of the evaluation
  evidence: 100% of what the RAG arm saw is scored against it. The docs now say so.

### Verified and found sound

Label-independent scoring (identical inputs score identically whether labelled `LLM` or
`RAG`); baseline reaching maximum grounding with no artificial penalty; missing inputs
never producing numbers across the full pipeline to CSV, summary and report; symlink
escape correctly refused by `safe_join`; temporary upload directories created `0700` and
removed; no `pickle`, `eval`, `exec`, `shell=True`; downloaded corpora and benchmarks
gitignored; ingestion order deterministic; no append-mode CSV writes anywhere.

## 8c. Final cleanup pass

Four targeted changes after the forensic review. No methodology was altered and no
results were produced.

**Reproduction entry points now share one interpreter.** `make reproduce` hardcoded
`.venv/bin/python` while `python scripts/reproduce.py` used the active interpreter, so on
a conda or pyenv setup the two could run against different installed dependencies. Make
now resolves, in order: an activated virtualenv, then `./.venv`, then `python3` on PATH —
and never creates a venv implicitly. `make env` prints which interpreter will be used and
why. Verified: with a virtualenv active, both entry points resolve to the same binary and
`--check` prints byte-identical diagnostics. (Make maps any failed recipe to exit 2 where
the script exits 1; this is documented in the Makefile.)

**Small-n effect sizes are marked, not suppressed.** At n=2 Cohen's *d_z* can exceed 3
while no inferential test is possible. The value is mathematically correct, so it is still
computed and reported — suppressing valid mathematics hides information. Instead
`PairedComparison` gained `effect_size_descriptive_only`, the Markdown table marks such
values with a dagger and explains it, and the JSON payload documents the flag. Every
result now carries n, effect size, whether a test ran, and power status together.

**The CI integrity job is now three layers.** The textual tripwires are kept but demoted:
`grep -E 'else 0\.(72|88|27|09)'` misses `else 0.720`, which is the same number —
confirmed by running both against that exact mutation. Layer 2 is a new
`scripts/check_integrity.py` that parses the AST and compares *values*, so every spelling
of 0.72 is caught while the same digits inside a docstring are correctly ignored. It also
checks that `score_answer` never compares `system` outside its argument validation, that
`*_proxy`/`*_ratio` functions never return a numeric literal, and that no module reaches
into `_dispatch`. Layer 3 is the behavioural suite, which remains the actual guarantee.

**The paper↔code framing was checked against the paper, not assumed.** Section III is
titled "Methodology: Survey-Based Comparative Framework"; Section III-D describes
normalizing values "from the selected papers" and encoding qualitative ratings as
0.9/0.75/0.5/0.25 where studies reported no figure; Table II is captioned "Aggregated…
(Normalized Scores)" and Section IV-A calls it "averaged across multiple studies". The
survey framing is well supported and is retained, now with citations so a reader can check
it. **One sentence in Section III runs the other way** — "comparing the results of LLMs
and RAGs using healthcare PDFs" — and is flagged in `docs/paper/README.md` for author
confirmation rather than resolved unilaterally.

## 9. Recommended next steps

1. `pip install -e '.[core,app,dev]'`, pull a model, and run
   `python scripts/reproduce.py` to produce the repository's first real run.
2. Scale to PubMedQA at n ≥ 200 — the starter set cannot support the paper's claims.
3. Use a **different** model as judge and record both in the manifest.
4. Swap the default embedding model for a biomedical encoder (PubMedBERT, MedCPT); the
   current general-purpose default understates the RAG arm.
5. Reconcile the paper's reported numbers with a real run. **If they differ, the paper's
   numbers stand as the survey-derived figures they are** — they come from the literature
   synthesis in Section III, not from this code, and the README now says so.
6. Build and run the Docker image to close the last unverified item.
7. Tag `v1.0.0-ismartcomp` once a real run exists; see [RELEASE.md](RELEASE.md).
