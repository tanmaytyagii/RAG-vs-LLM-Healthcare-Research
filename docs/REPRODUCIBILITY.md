# Reproducibility

How to reproduce a result, what is recorded about every run, and — importantly — what
this repository **cannot** make deterministic.

## Quick path

```bash
git clone https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research.git
cd RAG-vs-LLM-Healthcare-Research

python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[core,app,dev]'

# 1. Build a corpus with recorded provenance
python scripts/fetch_corpus.py --sample

# 2. Start a backend (default: Ollama)
ollama serve &
ollama pull llama3:8b-instruct

# 3. Confirm the environment before spending compute
python scripts/reproduce.py --check

# 4. Run
python scripts/reproduce.py
```

Or with `make`: `make install-all && make corpus && make reproduce-check && make reproduce`.

## Run artifacts

Each run writes one directory. Nothing is shared between runs and nothing is appended.

```
results/runs/20260918T223000Z_a1b2c3/
├── manifest.json          provenance: commit, seed, models, dataset, corpus, packages
├── metrics.csv            one row per (question, arm); missing values are empty cells
├── summary.json           per-metric means with the n behind each one
├── statistics.json        paired CIs, Wilcoxon tests, effect sizes, power flags
├── comparison_report.md   human-readable aggregate + statistics
├── evaluation_report.md   per-question answers and scores
└── plots/*.png            charts, each annotated with its n
```

`results/` contains **no committed run artifacts**, and CI enforces that. The only files
under `results/` in git are the quarantined
[`synthetic_demo/`](../results/synthetic_demo/README.md) artifacts, which are not data.

## The run manifest

`manifest.json` answers "where did this number come from". It records, when available:
run id and UTC timestamp; git commit **and whether the tree was dirty**; Python version
and platform; versions of 15 tracked packages; the random seed; LLM backend, model,
temperature, `max_new_tokens`, `top_p`; embedding model and retrieval backend; chunk size
and overlap; generation `top_k` and evidence `top_k`; dataset name, version and question
count; corpus id, document count and the SHA-256 of the corpus manifest; whether the judge
ran and which model judged; the exact command line; and free-text notes such as
"INCOMPLETE RUN".

**A field that was not recorded is `null`, never a guess.** `"git_commit": null` means the
SHA could not be determined — it does not mean "unknown version". A run with
`"git_dirty": true` is not reproducible from its commit alone.

**`config_source` says whether the configuration was observed or assumed.**
`BaselineLLM` and `RAGPipeline` accept per-instance config overrides, so the module-level
defaults in `config.py` are not necessarily what a run used. When a caller passes the live
objects — as `scripts/reproduce.py` and the notebook do — the manifest records
`"observed from live objects"`. When it does not, the manifest falls back to the defaults
and records `"module defaults"`, meaning those fields describe what would normally run,
not necessarily what did.

## Determinism: what a seed does and does not control

`config.EVALUATION_CONFIG.random_seed` (default 42) is consumed by
`provenance.seed_everything()`, which seeds `random`, `numpy`, `PYTHONHASHSEED`, and
`torch` when already imported. The seed is recorded in the manifest.

**Controlled by the seed**

- Bootstrap resampling in `stats_analysis` — CIs are exactly reproducible.
- Any NumPy or Python RNG use in scoring.

**Not controlled by the seed**

| Source | Why | Mitigation |
|---|---|---|
| LLM sampling at `temperature > 0` | Backend-side RNG this process cannot reach | Set `LLM_TEMPERATURE=0.0` |
| Remote endpoints (`hf_inference`) | Server-side model/version/batching changes | Pin a dedicated endpoint; record `llm_model` |
| Ollama model updates | A tag like `llama3:8b-instruct` can be re-pushed | Pin a digest; record it |
| GPU non-determinism | Non-deterministic reduction order in float kernels | `torch.use_deterministic_algorithms(True)`, at a speed cost |
| FAISS approximate search | Index build order affects neighbours | Ingest in sorted order (the scripts do) |
| Embedding model updates | Upstream weights can change under a fixed name | Pin the revision; record it |

**Therefore: bit-identical reproduction of generated text is not achievable with a hosted
or sampled backend, and this repository does not claim it.** What is reproducible is the
*analysis*: given the same `metrics.csv`, every statistic, figure and report regenerates
exactly. Re-running generation reproduces the *protocol*, not the tokens.

For the closest achievable determinism: `LLM_TEMPERATURE=0.0`, a pinned local model
digest, a pinned embedding revision, a verified corpus, and a clean git tree.

## Corpus provenance

`scripts/fetch_corpus.py` writes `corpus_manifest.json` recording, per document: source
URL, title, PMCID, licence, retrieval timestamp, byte count and SHA-256. Only
CC-licensed or public-domain articles are kept; everything else is skipped and listed
with a reason.

**The manifest describes the whole corpus directory, not one invocation.** Corpora are
built incrementally across several `--query` or `--pmcid` runs, and ingestion globs every
`.txt`/`.pdf` it finds, so a manifest covering only the latest batch would misdescribe
what was indexed. Entries accumulate, entries for deleted files are pruned, and any
document present but never fetched by the script is listed under `untracked`. `--verify`
**fails** when untracked documents exist: they would be ingested but are not recorded, so
the run would not be fully traceable.

```bash
python scripts/fetch_corpus.py --verify     # re-hash and compare; exits non-zero on drift
```

The SHA-256 of the corpus manifest is recorded in each run manifest as
`corpus_manifest_sha256`, so a run can be tied to an exact corpus state.

## Datasets

Benchmarks are downloaded explicitly, never at install time:

```bash
python scripts/download_dataset.py --list
python scripts/download_dataset.py --dataset pubmedqa
python scripts/reproduce.py --dataset pubmedqa --limit 200
```

BioASQ requires registration and cannot be redistributed; supply it with
`--dataset-path`. Benchmark questions are never modified — loaders normalize field names
only. See [`DATA_CARD.md`](DATA_CARD.md).

## Docker

```bash
docker build -t healthcare-rag-research:1.0.0 .
docker run --rm healthcare-rag-research:1.0.0 pytest tests/ -v
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/data:/app/data" \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  healthcare-rag-research:1.0.0 python scripts/reproduce.py
```

The image installs `[core,app,dev]` and **not** `[local]`; override with
`--build-arg EXTRAS=core,app,dev,local`. The build runs the test suite and fails if it
does not pass.

> **Status:** the Dockerfile has not been built and executed in the environment where it
> was authored (no Docker daemon was running). Treat it as unverified until a build
> succeeds. See "Remaining Limitations" in [`REPOSITORY_AUDIT.md`](REPOSITORY_AUDIT.md).

## Failure behaviour

`scripts/reproduce.py` refuses to start unless retrieval dependencies are importable, the
corpus is non-empty, the dataset loads, and the backend answers a probe. It prints the
exact command that fixes each problem and exits non-zero.

**There is no demo mode and no synthetic fallback.** No code path writes a metric that did
not come from a live model call. A partially failed run is reported as incomplete (exit
code 2) with the failures recorded in the manifest; it is never padded to look complete.

## Verifying someone else's run

1. Read `manifest.json`: check `git_dirty` is `false` and note the commit.
2. `git checkout <git_commit>`.
3. Compare `package_versions` with your environment.
4. `python scripts/fetch_corpus.py --verify` and compare `corpus_manifest_sha256`.
5. Re-run the analysis over the recorded `metrics.csv` — statistics and figures must
   match exactly.
6. Re-running *generation* will not reproduce the text token-for-token unless the backend
   is pinned and temperature is 0. Expect the direction of effects to reproduce; expect
   the third decimal place not to.
