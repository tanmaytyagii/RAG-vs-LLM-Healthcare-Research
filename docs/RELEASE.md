# Release Process

How to cut `v1.0.0-ismartcomp`, the tag that should correspond to the exact reproducible
state behind the camera-ready implementation.

> **No tag has been created.** Tagging is a deliberate, irreversible-ish act tied to the
> camera-ready; this document describes the process rather than performing it.

## Precondition: a real run must exist

**Do not tag a release whose results directory has never held a real run.** At the time of
this writing the repository contains the machinery to produce results and no results. The
release should represent a state someone can verify, which means at least one committed or
published run with a manifest.

Before tagging:

- [ ] `python scripts/reproduce.py` has completed on a real backend
- [ ] The run's `manifest.json` shows `"git_dirty": false`
- [ ] Any number cited in the paper is either traceable to that run, or explicitly
      labelled in the README as survey-derived rather than produced by this code
- [ ] `results/synthetic_demo/` is still clearly marked and not referenced as evidence

## Checklist

```bash
make check                              # lint + 156 tests
python scripts/fetch_corpus.py --verify # corpus checksums intact
python scripts/reproduce.py --check     # environment validates
docker build -t healthcare-rag-research:1.0.0 .
git status --porcelain                  # must be empty
```

- [ ] `pyproject.toml` version matches the intended tag
- [ ] `CITATION.cff` `version` and `date-released` updated
- [ ] README results section reflects reality
- [ ] `docs/REPOSITORY_AUDIT.md` limitations still accurate
- [ ] CI green on `main`

## Tagging

```bash
git tag -a v1.0.0-ismartcomp -m "iSmartComp 2026 camera-ready implementation"
git push origin v1.0.0-ismartcomp
```

Then create a GitHub Release from the tag. Suggested notes:

> Companion implementation for "Evaluating RAG and LLM Architectures for Evidence-Grounded
> Healthcare AI", iSmartComp 2026.
>
> This release contains the evaluation harness, the paired statistical analysis, and the
> reproduction pipeline. See `docs/REPOSITORY_AUDIT.md` for the pre-publication audit and
> `docs/EVALUATION_PROTOCOL.md` for the exact comparison protocol.
>
> Reproduce with: `pip install -e '.[core,app]'` → `python scripts/fetch_corpus.py --sample`
> → `python scripts/reproduce.py`.

## Versioning

Semantic versioning, with one project-specific rule:

**A change that alters what a metric means, or how a number is produced, is a MAJOR
change** — even if the code change is small. Readers compare numbers across versions, and
silently changing a metric's definition invalidates that comparison. Renaming
`factual_accuracy` to `lexical_overlap_proxy` is exactly such a change.

- **MAJOR** — metric semantics, evaluation protocol, or manifest schema changes
- **MINOR** — new benchmarks, backends or metrics, backward compatible
- **PATCH** — bug fixes that do not change any recorded number

## Zenodo DOI

> **No DOI exists for this repository.** Do not add a DOI badge, and do not cite a DOI,
> until Zenodo has actually minted one. The steps below are the procedure, not a claim.

1. Sign in at [zenodo.org](https://zenodo.org) with the GitHub account that owns the repo.
2. Go to **GitHub** in your Zenodo profile and toggle the repository **on**. Zenodo only
   archives releases created *after* the toggle is enabled — enable it before tagging.
3. Create the GitHub Release as above. Zenodo archives it and mints a DOI, typically
   within minutes.
4. Zenodo issues two DOIs: a **concept DOI** that always resolves to the latest version,
   and a **version DOI** fixed to this release. **Cite the concept DOI in the paper** so
   the citation survives later releases.
5. Only then, add the badge to the README:

   ```markdown
   [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
   ```

6. Add the DOI to `CITATION.cff` under `identifiers:` and to the README BibTeX block.
7. Check the Zenodo record's authors and licence — it is populated from `CITATION.cff`,
   so errors there propagate.

## Post-release

- [ ] Verify the Zenodo record lists all five authors correctly
- [ ] Confirm the archived snapshot builds and its tests pass
- [ ] Update the paper's camera-ready with the repository URL and concept DOI
- [ ] Open issues for the items in `docs/REPOSITORY_AUDIT.md` §9

## Unreleased upgrade review

Review the [upgrade report](UPGRADE_REPORT.md), annotation and data rights, CI results on the actual pull request, and a genuine run before archival release. The paper DOI belongs to the publication citation. Mint a separate software DOI only through an authorized archival release.

## Prepared release notes

The first release candidate adds paired controlled and practical experiment modes, independent references, native benchmark scoring, durable attempt and prompt records, offline reproducibility, and safe FAISS index persistence. A two-question smoke test and five-question controlled pilot were run locally using real inference and embeddings. See the [final validation report](FINAL_VALIDATION_REPORT.md) for observed effects and limitations. Review licensing before distributing any generated or corpus content.

Suggested GitHub description: Reproducible paired evaluation of retrieval-augmented and closed-book language models for healthcare question answering.

Suggested topics: retrieval-augmented-generation, healthcare-ai, medical-question-answering, llm-evaluation, faiss, reproducible-research, research-software.


## Post-pilot release candidate

Adds structured JATS cleaning, section-aware passage provenance, bounded context selection and output diagnostics. Includes a real frozen development ablation and a checksum-backed comparison view. The strict native format failed on every observed answer in that development exercise. Neither the exploratory pilot nor this ablation establishes factual or clinical validity. Hosted CI, owner review and any required container validation remain release gates.

Suggested description: Auditable paired evaluation of closed-book and retrieval-augmented language models for healthcare questions.

Suggested topics: retrieval-augmented-generation, llm-evaluation, healthcare-ai, medical-question-answering, faiss, reproducible-research.
