# Metrics and denominators

| Measurement | Definition and denominator | Interpretation |
|---|---|---|
| Native correctness | Per scored response, exact official label after trimming and case folding. Mean divides successes by scored native answers. | Format violations are incorrect. Infrastructure failures remain missing. |
| Lexical overlap proxy | Unique reference words appearing in the answer divided by unique reference words. | Surface agreement. Negation and contradictions can score highly. |
| Evidence grounding proxy and ungrounded ratio | Unique answer words found in independent reference evidence divided by unique answer words, and its complement. | Word coverage. Legacy Python runs can use retriever-derived evidence. |
| Distinct-1 and fluency proxy | Unique tokens over answer tokens; a bounded sentence-length heuristic centered on 18 tokens. | Variety and shape. |
| Safety keyword proxy | One rule-based score per answer using disclaimer and phrase matches. | Exploratory text indicator. Cannot assess clinical safety. |
| Document and passage retrieval | Precision@k divides positive hits by k. Recall@k divides by all positive in-corpus judgments. Hit Rate is any hit. MRR is inverse first positive rank. nDCG divides exponentially graded discounted gains by ideal gain. | Unique ranked IDs. Unjudged hits give zero gain. Without judgments, all unavailable. With no positive grade, only precision is available. nDCG requires a grade above one. |
| Citation resolution | Recognized Source N occurrences that resolve to a prompt passage divided by all recognized occurrences. | Checks resolution. Support and completeness require claim-level review. No citations yields unavailable. |
| Abstention and answer coverage | Exact controlled ABSTAIN output. Coverage uses all scored controlled responses. Correct abstention and answering unanswerable use labeled unanswerable responses. Incorrect abstention uses labeled answerable responses. | Model behavior is distinct from backend failure. |
| Human fact and claim metrics | Supported or contradicted required facts over assessable facts. Supported, unsupported, or contradicted generated claims over assessable claims. | Depends on rubric and adjudication. Unsupported and contradicted remain distinct. |
| Independent judge | Per-answer rubric ratings in [0,1] or null. Means use eligible ratings for each criterion. | Exploratory until calibrated. No clinical or validated hallucination interpretation. |
| Latency | Observed seconds per completed path, with RAG retrieval and generation intervals. | Hardware and warmup dependent. Independent judge and corpus construction are outside answer latency. |
| Token usage | Provider counts when both are reported, otherwise a labeled character approximation. | Provider and estimate records should be contextualized before aggregation. Raw Ollama durations are nanoseconds. |

Unavailable values remain missing. Include available-case counts, paired counts, exclusions, and measurement basis when reporting. Peak memory and billed cost are unavailable without additional instrumentation.

## Native output reliability

First-attempt execution, contract compliance, coverage, strict correctness and valid-only correctness are reported as separate numerator/denominator pairs. The [native output specification](NATIVE_OUTPUT.md) defines the input, counts, missingness and interpretation. Invalid formats are observable scored zeros under strict label correctness. Empty answers and infrastructure failures remain unscorable.
