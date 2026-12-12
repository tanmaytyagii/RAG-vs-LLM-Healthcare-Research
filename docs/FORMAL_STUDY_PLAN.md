# Proposed formal study

Use a pinned English-source MedQA test export for a controlled retrieval intervention. MedQA presents public options and an official answer index. The Hugging Face mirror lists its dataset license as unknown. The upstream code license alone does not clear the data or redistribution. Obtain applicable terms and freeze the dataset revision, split fingerprint, and article licenses before committing to this design. Do not redistribute the dataset without clearance. [Original MedQA project](https://github.com/jind11/MedQA) · [English-source mirror](https://huggingface.co/datasets/bigbio/med_qa)

## Primary analysis

The primary estimand is RAG minus closed-book question-level official-option accuracy. Both arms use the same model digest, options, prompt instructions, seed policy, decoding, and answer parser. Only RAG receives retrieved passages. Exact case-folded option matching is the scoring rule. A returned answer that violates the required format is incorrect. A backend or retrieval failure is missing and is accounted for separately.

Before generation, freeze eligibility, including language, split, readable options, and a valid label. Randomly select eligible questions with a recorded seed or use the entire eligible test split if the approved resources allow. Where available, identify duplicated or clustered questions by source or topic before selection. Freeze a separate rights-cleared clinical reference corpus with no benchmark questions, answer keys, question explanations, assessment files, patient identifiers, or protected records. Screen source IDs, overlaps, normalized text, and likely duplicates. Document residual pretraining and clustering limitations. Select the corpus independently of outcomes.

For complete pairs, report absolute accuracy difference in percentage points, discordance counts, a two-sided exact McNemar result, and a paired bootstrap confidence interval. Pairwise independence and representative sampling justify the independent-pair calculation. If meaningful source clustering exists, revise the design prospectively and use cluster-aware uncertainty. Report failure rates by arm and worst-case missingness bounds for the selected population. Report lexical overlap, citation resolution and runtime descriptively. If secondary significance tests are prespecified, list the family and apply Holm adjustment.

## Sample planning

A **5 percentage-point** absolute difference is the proposed minimum meaningful effect. With two-sided alpha 0.05, 80% power, assumed 0.20 discordance, and independent pairs, the exact McNemar planning function first crosses 0.80 at 658 usable pairs. With 10% unusable pairs, plan 732 attempted questions. Discordance assumptions of 0.15 and 0.25 require 498 and 817 usable pairs, or 554 and 908 attempted with the same allowance.

These are prospective assumptions, not estimates from the starter pilot. Confirm discordance, clustering, eligibility, and budget before freezing sample size. The formal study has not been run.

## Readiness gates for the proposed MedQA study

The source repository was independently located at revision [27b02f66aac217933c9648a06f82e9f720377925](https://github.com/jind11/MedQA/commit/27b02f66aac217933c9648a06f82e9f720377925). That identifies source documentation. The actual authorized dataset export and corpus have yet to be selected and hashed. The [mirror dataset card](https://huggingface.co/datasets/bigbio/med_qa) lists the data license as unknown and shows option identifiers and `answer_idx`. Verify the exact authorized archive, split, options and labels before enrollment.

Before opening the confirmatory test set, verify `schema-v1` with the chosen model and exact MedQA option vocabulary on a separate authorized development split. Declare a compliance criterion, seed, sampling unit, corpus release and failure-handling plan. Freeze the contract selection before confirmatory generation. If structured output is adopted, score its parsed official option and retain the same missingness policy. PubMedQA development compliance does not establish MedQA reliability.
