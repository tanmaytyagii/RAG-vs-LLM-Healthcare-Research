# Data Card

Every dataset and corpus this repository touches, where it comes from, and what it may be
used for.

## 1. Bundled starter question set

**File:** `data/healthcare_dataset.csv` · **Size:** 10 questions · **Licence:** MIT
(authored for this repository)

Ten clinical questions across emergency medicine, endocrinology, pulmonology, cardiology,
pharmacology, oncology, psychiatry and hematology, each with a keyword-style reference
answer and a nominal source filename.

**This is not a benchmark and must not be reported as one.**

- **n = 10 cannot support a statistical claim.** Every analysis over this set is flagged
  `underpowered` by `stats_analysis` (threshold: 20 valid pairs), by design.
- Reference answers are **keyword lists**, not prose ("fever chills rapid heart rate…").
  They suit `lexical_overlap_proxy` and little else.
- The `relevant_sources` column names PDFs that **are not distributed with this
  repository**. Retrieval precision/recall against these labels is `None` unless a corpus
  with exactly these filenames is supplied.
- Questions were authored by the repository authors, not sampled from clinical practice.
  Coverage, difficulty and phrasing are unvalidated.

**Intended use:** verifying that the pipeline runs end to end. Nothing else.

## 2. Retrieval corpus (PubMed Central Open Access)

**Location:** `data/sample_medical_papers/` · **Built by:** `scripts/fetch_corpus.py` ·
**Source:** NCBI E-utilities over the PMC Open Access subset

Not vendored — no article text is committed to this repository. The corpus is rebuilt on
demand, and `corpus_manifest.json` records for each document: source URL, title, PMCID,
licence, retrieval timestamp, byte count and SHA-256.

**Licence filter.** Only articles whose JATS metadata declares a Creative Commons or
public-domain licence are kept. Everything else is skipped and listed with a reason —
PMC's "open access" filter includes articles whose terms do not permit redistribution.

**Note on CC BY-NC-ND.** The sample corpus can include ND-licensed articles. Text is
extracted for local indexing and is never redistributed by this repository, so no
derivative is published. Users who redistribute a built corpus must check each document's
licence themselves; the manifest records what each one is.

**Known limitations**

- `--sample` pins two PMCIDs for determinism; two documents is a *toy* corpus, adequate
  for smoke tests and inadequate for a retrieval claim.
- Text is flattened from JATS XML — tables, figures and formulas are lost.
- The corpus is not curated for clinical authority. A PMC article is not a clinical
  guideline, and retrieval quality against it is not evidence about retrieval against
  guidelines.
- Coverage is whatever the query returned; there is no systematic sampling frame.

## 3. External benchmarks

Downloaded explicitly via `scripts/download_dataset.py`. None are vendored.

### PubMedQA
MIT · https://pubmedqa.github.io/ · `--dataset pubmedqa`

Biomedical QA from PubMed abstracts. The loader uses `LONG_ANSWER` as the reference.
The `final_decision` label (yes/no/maybe) is **not** used as a reference answer: a
three-way label cannot be scored against a generated paragraph by lexical overlap, and
doing so would manufacture a metric.

> Jin et al. 2019. *PubMedQA: A Dataset for Biomedical Research Question Answering.* EMNLP-IJCNLP.

### MedQA
MIT · https://github.com/jind11/MedQA · `--dataset medqa`

USMLE-style multiple-choice questions, fetched from the `bigbio/med_qa` HuggingFace
mirror (requires the `[benchmarks]` extra).

**Format mismatch, stated plainly:** MedQA references are short option strings, so
`lexical_overlap_proxy` is especially uninformative here. Prefer `--judge` for MedQA, and
report the judge model.

> Jin et al. 2021. *What Disease does this Patient Have?* Applied Sciences 11(14).

### BioASQ
**Registration required; redistribution not permitted** · http://bioasq.org/

Not downloadable by this repository, by design. Register, accept the terms, download, and
pass `--dataset-path`. The loader reads `ideal_answer` as the reference.

BioASQ is the only one of the three that ships expert-annotated supporting passages, which
would allow evaluation evidence independent of the retriever and so remove the
[evidence-overlap confound](EVALUATION_PROTOCOL.md#known-confound-evidence-overlap). That
is recorded as future work.

> Tsatsaronis et al. 2015. *An overview of the BIOASQ large-scale biomedical semantic indexing and question answering competition.* BMC Bioinformatics 16:138.

## Modification policy

**Benchmark questions are never modified.** Loaders normalize field *names* into
`QuestionItem` and do nothing else: no rewording, no filtering by difficulty, no dropping
of items models find hard. `--limit` truncates deterministically from the start of the
file and the resulting count is recorded in the run manifest.

## Ethical and safety considerations

- **No patient data.** Every source is published literature. No PHI is processed, stored
  or transmitted. MIMIC-IV is referenced in the paper's survey but is **not** used here;
  it would require credentialed access and a DUA.
- **Not a clinical system.** Outputs are research artifacts. Nothing here is validated for
  clinical use and nothing should inform patient care.
- **Known biases.** The literature skews to English-language, high-income-setting,
  well-funded research areas. Retrieval inherits those biases, and this repository does
  not correct for them.
- **Uploaded documents** stay on the machine running the app. Filenames are sanitized
  (`file_utils`) and files are staged in a private temporary directory.
