# Contributing

Thanks for your interest. This is a research repository attached to a published paper, so
contributions are held to one standard above all others: **every number must be traceable
to the run that produced it.**

## Non-negotiable rules

1. **Never commit fabricated, placeholder or estimated results.** If a number did not come
   from an executed run, it does not go in the repository. This is not a style preference
   — it is the defect this codebase was audited to remove
   ([REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md)).
2. **A metric without its input is missing, not estimated.** Return `None`. Never
   substitute a plausible default, and never one that matches a published value.
3. **Both arms are scored identically.** Any change that treats the baseline and RAG arms
   differently at *evaluation* time will be rejected. Retrieval is the variable at
   generation time only ([EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md)).
4. **Metric names must state what is computed.** If it measures token overlap, it is named
   for token overlap.
5. **No run artifacts in `results/`.** CI enforces this.

## Setup

```bash
git clone https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research.git
cd RAG-vs-LLM-Healthcare-Research
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[core,app,dev]'
make check     # lint + tests
```

## Before opening a pull request

```bash
make format    # ruff format + autofix
make check     # lint + full test suite
```

- [ ] Tests pass and **require no API key or network access**. Mock external calls;
      `tests/conftest.py::FakeLLM` is the pattern.
- [ ] New metrics are documented in [METRICS.md](docs/METRICS.md) with their limitations
      stated, not just their definition.
- [ ] Changes to evaluation semantics are reflected in
      [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).
- [ ] New configuration is recorded in the run manifest (`provenance.build_manifest`).
- [ ] Commits are focused; unrelated reformatting is separated out.

## Changes that need discussion first

Open an issue before: changing a metric's definition or name; altering the evaluation
protocol; changing the manifest schema; or adding a dependency to the base install.
These affect comparability across versions — see the MAJOR-version rule in
[RELEASE.md](docs/RELEASE.md).

## Reporting a methodological problem

If you believe a result is unsound, a metric misleading, or a comparison unfair, please
open an issue with the "Methodological concern" label. **These get priority over feature
requests.** The audit that produced the current design started with exactly that kind of
observation, and the repository is better for it.

## Attribution

[CITATION.cff](CITATION.cff) records the software creators and the published IEEE paper citation. [Software creator credits](README.md#software-creators)

## Licence

Contributions are accepted under the [MIT Licence](LICENSE).

## Current offline workflow

Use `pip install -e '.[dev,integration]'` and run `make validate integrity smoke-test coverage`. Integration uses real FAISS and deterministic embeddings with synthetic fixtures, and blocks Python network access. Add a regression test for changed scientific assumptions. Document experiment mode, evidence roles, endpoint, denominator, and limitations alongside changes.

Before release, review the [final validation report](docs/FINAL_VALIDATION_REPORT.md) and run GitHub Actions on the reviewed branch. Do not stage local corpora, model files, or generated run artifacts.
