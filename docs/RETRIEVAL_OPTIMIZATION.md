# Retrieval optimization and output diagnostics

MiniLM and FAISS remain the dense reference. The candidate set can be expanded with `--candidate-k`. `--deduplicate-context` keeps the first selected passage of each normalized text value. The selector evaluates ranked candidates in order and records selection, duplicate, depth, or budget decisions. It does not use similarity as a calibrated relevance probability. Provider results and measured scores stay separate from these operational diagnostics.

With `--context-token-budget N --context-tokenizer /path/to/tokenizer.json`, the numbered context block is counted by that exact local tokenizer without added special tokens. Pin and verify the tokenizer against the generator before interpreting it as generator tokenization. Without the file the budget strictly bounds UTF-8 bytes and is recorded as `utf8_bytes_proxy`, not provider tokens. The limit excludes the system message and question. RAG adds no over-budget passage and does not cut one mid-sentence. Selected ranks become contiguous source numbers, and original candidate ranks remain in decision records. Provider token counts and prefill/decode timing remain observable separately when supplied.

`--expected-answer-language en` appends the same instruction to both controlled system prompts. The diagnostic flags substantially non-Latin script and excludes numbered citations from the check. It cannot reliably distinguish languages using Latin script or detect every short mixed-language response. It records invalid native labels, unresolved or malformed Source N citations and provider length finishes, while keeping the original text. Abstention, empty provider answers, provider schema failures, and execution failures have separate indications. No retry or translation policy was added. Native format violations remain objective incorrect answers; completed answer-quality flags do not convert them into infrastructure failures.

Metrics still separate correctness, lexical overlap, citation resolution, independent annotated support and clinical safety. Annotated facts and claims remain optional independent evaluator inputs. No judge or qualified clinical adjudication was added by this change.

Query embedding, vector search, selection, ingestion, embedding initialization, document embedding and FAISS construction are timed separately. Provider timing has its own semantics. The local dashboard displays exclusion and context decisions, language and format flags, and run categories. Hybrid retrieval and reranking remain optional future experiments because the present diagnostic primarily implicates preprocessing and source coverage.

~~~bash
python scripts/summarize_development.py results/runs/RUN_A results/runs/RUN_B results/runs/RUN_C results/runs/RUN_D
~~~
