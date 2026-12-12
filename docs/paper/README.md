# Paper Assets

Materials relating to the iSmartComp 2026 paper.

## Publication

**Title:** Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI
**Venue:** 2026 International Conference on Intelligent and Smart Computing (iSmartComp)
**Authors:** Tanmay Tyagi, Ashok Kumar Rai, Khushi Saroha, Rohan Sharma, Jallipalli Pramod
**Affiliation:** School of Computer Science and Technology, Bennett University, Uttar Pradesh, India
**eCF Paper ID:** ismartcomp2026-1197
**Publisher:** IEEE

## What is not here, and why

**No PDF of the paper is included.** The authors signed the IEEE Electronic Publication
Agreement, which transfers copyright to IEEE. Under IEEE's author-posting policy:

| Version | Posting to a personal/institutional site or repository |
|---|---|
| Submitted (preprint) | Generally permitted, with an IEEE copyright notice added on acceptance |
| **Accepted** (author's final, pre-copyedit) | Generally permitted, with the required notice and DOI link |
| **Published** (IEEE Xplore PDF) | **Not permitted** except via IEEE's own sharing mechanisms |

**Verify the current policy before posting anything.** IEEE's terms change, and the
signed agreement governs. Start from IEEE's author posting policy and the executed
agreement, not from this table.

If the accepted manuscript is posted here, IEEE requires a notice of this form on the
first page:

> © 2026 IEEE. Personal use of this material is permitted. Permission from IEEE must be
> obtained for all other uses, in any current or future media, including
> reprinting/republishing this material for advertising or promotional purposes, creating
> new collective works, for resale or redistribution to servers or lists, or reuse of any
> copyrighted component of this work in other works.

## Layout

```
docs/paper/
├── README.md              this file
├── figures/               figure sources and generation scripts
└── (accepted_manuscript.pdf)   only if posting is confirmed permissible
```

## Figures

The paper's Fig. 1 (methodology framework) and Fig. 2 (confusion matrix comparison) were
produced outside this repository. To make them reproducible, place their sources in
`figures/` — TikZ/LaTeX source, or a script that regenerates them from run output.

**Important:** the paper's Table II, Table III and Fig. 2 report values synthesized from
the twenty surveyed papers, **not** measurements produced by this code. Any figure
regenerated from a run in this repository is a different artifact and must be labelled as
such. See the README's Results section.

## Relationship between the paper and this code

The repository states throughout that the paper's reported figures are **survey
aggregates**, not outputs of this code. That statement was checked against the paper text
rather than assumed. The evidence:

| Source in the paper | What it says |
|---|---|
| Section III, title | "Methodology: **Survey-Based** Comparative Framework" |
| Section III, ¶1 | "Instead of making a new model, it brings together and checks existing research from recent papers." |
| Section III-A | "A total of 20 papers were selected based on inclusion criteria" |
| Section III-D | "All quantitative values **from the selected papers** were normalized to a [0,1] scale… Where exact numerical results were unavailable, qualitative ratings were encoded as: Excellent (0.9), Good (0.75), Moderate (0.5), Poor (0.25)." |
| Table II, caption | "**Aggregated** Comparative Performance of RAG vs. LLM Systems (Normalized Scores)" |
| Section IV-A | "Table II summarizes normalized performance scores **averaged across multiple studies**." |
| Section IV, ¶1 | "based on findings **drawn from seven representative healthcare studies**" |
| Table IV, caption | "**Conceptual** Confusion Matrix", from "1,000 QA instances **aggregated from surveyed studies**" |

Section III-D is decisive on its own: it describes encoding *qualitative* ratings as
numeric scores (0.9 / 0.75 / 0.5 / 0.25) where studies reported no figure. That is a
literature-synthesis procedure. No software run produces a number that way.

**The repository therefore does not reproduce Tables II–IV, and does not claim to.**

### ⚠️ One point for the authors to confirm

Section III contains a sentence that reads differently from the rest:

> "This study fills that gap by comparing the results of LLMs and RAGs **using healthcare
> PDFs**. The focus is on how accurate they are, how clear their answers are, and how
> helpful they are in real situations…"

Taken alone, "using healthcare PDFs" describes a direct experiment — and ingesting
healthcare PDFs is exactly what this repository does. A reader could reasonably take that
sentence as describing this code, which would contradict the survey framing everywhere
else in the paper.

Nothing in the repository resolves the ambiguity, so it has not been resolved here. **The
authors should confirm which reading is intended** and, if the survey reading is correct,
consider rewording that sentence in the camera-ready so the two cannot be confused. The
repository's wording is deliberately conservative pending that confirmation.

### Note for a reader holding only this repository

The paper itself is not distributed here (see above), so a reader with only the repository
cannot check the quotations in the table. They are drawn from the accepted manuscript and
are cited by section so they can be verified against it.

## Publication identifier

The project owner supplied paper DOI `10.1109/iSmartComp69669.2026.11801337` and the [IEEE Xplore record](https://ieeexplore.ieee.org/document/11801337). Independent publication lookup was unavailable during this upgrade. [DOI link](https://doi.org/10.1109/iSmartComp69669.2026.11801337)

On 12 December 2026 the IEEE-deposited [Crossref record](https://api.crossref.org/works/10.1109/iSmartComp69669.2026.11801337) confirmed the title, author order, event name, year and DOI. The DOI redirected to IEEE Xplore document 11801337. The full IEEE page was unavailable to the browser verifier.
