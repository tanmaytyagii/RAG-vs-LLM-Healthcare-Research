# Evaluation protocol

## Controlled retrieval intervention

Estimate the paired difference when one language model receives retrieved context under shared instructions and output requirements. Both arms receive the same question and public options. Only RAG receives an evidence block. Gold labels, references and answerability never enter generation. One generator instance is shared by the CLI, and the harness validates matching settings. Seeded alternating arm order reduces systematic warmup differences. Context length, content, and truncation are part of the actual intervention; provider load and nondeterminism can still affect measurements.

## Practical system comparison

Use a conventional closed-book answer policy and a practical RAG policy that requests citations and context-dependent abstention. Interpret effects as differences between the two complete systems. Each run has one protocol mode and one task. The legacy Python path retains the historical shared retriever-derived scoring evidence for compatibility. Its results cannot establish independent factual support.

## Evidence roles

1. Independent correctness references include benchmark labels, reference answers, independently selected passages, gold facts, and answerability. Keep these inputs outside generation and out of the index. Hold out supporting documents where valid. The explicit supporting-overlap flag allows benchmark-intended passage/source overlap. Gold references remain evaluation inputs.
2. Actual generation evidence is recorded by rank, stable IDs, score, and citation mapping. Claim-level reviewers use it to assess RAG faithfulness. Accuracy requires independent criteria.
3. Retrieval labels grade IDs present in the indexed corpus. Document and passage judgments are independent of which system answers the question.

The implementation checks source IDs, normalized exact reference overlap and bounded near duplicates. Optional comparison splits are checked for repeated normalized questions and stable upstream IDs where available. Short references, unparsed text, paraphrases, and unknown pretraining membership remain limitations.

## Primary endpoint

The proposed first formal analysis uses controlled MedQA English-source test questions and paired binary official-option correctness. A model format violation counts as incorrect. Infrastructure failures contribute no answer score and remain in the ledger and binary sensitivity bounds. PubMedQA native label scoring is available under the same strict answer convention. Upstream context-supplied PubMedQA is a distinct task outside this paired CLI.

A confirmatory run requires an approved corpus, versioned dataset, sampling and missingness plan, a meaningful effect, and power planning before outcomes are observed. Starter and CLI runs are exploratory by default. [Statistics](STATISTICAL_ANALYSIS.md)

The 2026 starter pilot followed the controlled, open-ended protocol with a frozen four-source corpus. No native accuracy, validated factual correctness, or clinical endpoint was measured. The [validation report](FINAL_VALIDATION_REPORT.md) records the complete paired observation counts. [Formal study proposal](FORMAL_STUDY_PLAN.md)

Post-pilot development runs require a frozen plan hash, question IDs, dataset identity and checksum, corpus manifest, and named ablation. Both controlled arms share the optional English instruction. A completed output with an invalid single-label format is incorrect under the prespecified native policy. The numerical result does not adjudicate any clinical proposition. [Development ablation](DEVELOPMENT_ABLATION_REPORT.md)

## Native response contracts in 2.0

The same versioned [native contract](NATIVE_OUTPUT.md) applies to both controlled arms. Only RAG receives passages, and the retrieval query is the public question text without answer-format instructions. A new contract version requires a separately identified configuration, with first-attempt execution, compliance and scoring denominators reported separately.
