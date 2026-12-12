# Data card

| Input | Intended role | Fields and caveats |
|---|---|---|
| Starter CSV | Smoke testing | Ten authored questions and text references. Historical filenames are illustrative. |
| PubMedQA | Native decision or open-ended comparison | Preserves IDs, yes/no/maybe decisions, long answers, PubMed IDs and context metadata. Upstream-provided abstracts stay out of the paired prompts. [Upstream](https://github.com/pubmedqa/pubmedqa) |
| MedQA | Native option or open-ended comparison | Preserves options, official answer label and source metadata. Check archive terms for the chosen distribution. [Upstream](https://github.com/jind11/MedQA) · [English-source mirror](https://huggingface.co/datasets/bigbio/med_qa) |
| BioASQ | Open-ended comparison | Accepts list and object containers. Retains exact and ideal answers, type, references and snippets. Supply an authorized local export under the applicable edition's terms. [BioASQ](https://bioasq.org/) |
| PMC-derived or supplied TXT/PDF | Retrieval corpus | Fetcher records source licenses and checksums. The CLI verifies a supplied corpus manifest and records hashes of consumed documents. |

The evaluator validates each dataset before truncating file order with `--limit`. The run records actual file hashes and IDs and can record supplied split and revision. Use `--other-split` to check known comparison files. The test name or a user-supplied split is metadata and does not prove split integrity.

The optional reference sidecar is JSON with `schema_version: 1`, a `revision`, and a `questions` object keyed by question ID. Per-question fields are `reference_answer`, `reference_evidence`, `reference_sources`, `gold_facts`, `answerable`, `document_judgments`, and `passage_judgments`. Supply lists for the text collections, boolean or null for answerability, and ID-to-grade maps (integer 0–10) for judgments. Document filenames can be resolved to content hashes. Document annotation origin, applicable terms, and review history.

Use rights-cleared sources and authored synthetic test fixtures. Keep patient-identifiable material, private records, credentials, and restricted datasets out of shared project directories and outputs.
