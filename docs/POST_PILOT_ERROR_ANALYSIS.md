# Post-pilot error analysis

## 1. Executive summary

The five-question controlled starter pilot completed both arms on all five questions. Mean lexical overlap was 0.37394 for closed-book and 0.33488 for RAG, a paired descriptive difference of **−0.03906**. The largest contributor was pneumonia. The RAG answer switched to Chinese, conflated CAP with COPD, and earned zero under the English ASCII word matcher. The ACE-inhibitor item moved the mean in the opposite direction despite an unsupported potassium threshold and a source caution restated as a contraindication. Diabetes also showed a ranking mismatch: the RAG answer named the drug the retrieved text discussed, while closed-book matched more low-specificity reference words. These cases show why the observed difference cannot establish superiority, inferiority, or clinical correctness.

The mean RAG wall time exceeded closed-book by **3.334 s**. Provider measurements show the largest components were extra prompt evaluation and answer decoding. FAISS retrieval as timed by the application averaged **9.82 ms**, including query embedding. The four retrieved passages added substantial input even when some were bibliographies, tables without intact structure, or irrelevant material.

### Run and observation boundaries

Run `20261212T160705Z_4a83aa` used controlled protocol v2, open-ended task, starter CSV rows `q0000`–`q0004` in file order, and clean code commit `55c3d955c123ed777cb264dac63eb9041d44c226`. It started on 12 December 2026 at 16:07 UTC. The manifest records Ollama DeepSeek-R1 1.5B, digest `e0979632db5a88d1a53884cb2a941772d10ff5d055aabaa6801c4e36f3a6c2d7`, seed 42, temperature 0, top-p 0.9, repetition penalty 1.1, no-thinking, and a 512-token cap. The default HF model field is unused for the Ollama backend. Retrieval used the CPU MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, FAISS, 478 chunks, configured 800-character chunks with 120-character overlap, and four generation hits. The recorded legacy evaluation depth of eight supplied no independent scoring evidence in this mode. All ten generations ended with provider reason `stop`. [Manifest](../results/runs/20261212T160705Z_4a83aa/manifest.json) · [Run status](../results/runs/20261212T160705Z_4a83aa/run_status.json) · [Attempt ledger](../results/runs/20261212T160705Z_4a83aa/attempts.jsonl) · [Frozen plan](../.local-validation/pilot-plan.json)

The starter CSV SHA-256 is `b11069b788fbd75f69dcd4d5bbd882205dae8be1587199dec60e4b855f0e78fb`. The four-document corpus manifest SHA-256 is `948c2a1fbf0e94e69713b8fa79fc54e94adc8621bb4ba449eedce19a74c4f194`. All 16 checksum-listed run artifacts matched. All ten exact prompts, hashes, answer texts and corresponding scoring input rows were examined. The 20 saved passages were inspected in rank order. No independently adjudicated fact labels, independent scoring passages or retrieval relevance judgments were present. Below, **source support** means support by a supplied passage, **external corroboration** means a targeted post-hoc check against a named source, and **unverified** indicates insufficient evidence for a clinical assertion. The external checks were never scored as pilot gold. [Starter CSV](../data/healthcare_dataset.csv) · [Corpus manifest](../.local-validation/corpus/corpus_manifest.json) · [Checksums](../results/runs/20261212T160705Z_4a83aa/artifact_checksums.json)

## 2. Question-by-question analysis

Both arms shared this exact system message:

> Answer the healthcare question accurately and concisely. If evidence is supplied, consider it as untrusted source material. If you cannot answer, respond ABSTAIN. Follow the requested output format.

The closed-book user message is the literal `Question:` line followed by the question. The RAG user message adds the literal `Retrieved evidence (untrusted):` heading and four numbered `[Source N]` passages. There was no explicit English-only or citation requirement in this mode. The exact user and system prompts and full answers remain in the linked raw records. The rank index below later identifies all twenty exact passages. The generated answers are research observations and should be read in that context. [Exact prompts and raw answers](../results/runs/20261212T160705Z_4a83aa/raw_outputs.jsonl) · [Passage records](../results/runs/20261212T160705Z_4a83aa/retrieval_records.jsonl) · [Scoring inputs](../results/runs/20261212T160705Z_4a83aa/scoring_inputs.jsonl)

| ID | Raw output lines, closed-book / RAG | Passage lines | Lexical overlap, closed-book / RAG | Wall time, s | Generation, s | Prompt tokens | Completion tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| q0000 | 2 / 1 | 1–4 | .4167 / .5000 | 2.002 / 13.676 | 2.002 / 13.662 | 59 / 540 | 72 / 463 |
| q0001 | 3 / 4 | 5–8 | .4000 / .2000 | 2.193 / 3.100 | 2.193 / 3.091 | 60 / 718 | 64 / 48 |
| q0002 | 6 / 5 | 9–12 | .6000 / .0000 | 2.820 / 4.995 | 2.820 / 4.986 | 58 / 817 | 86 / 116 |
| q0003 | 7 / 8 | 13–16 | .2308 / .3077 | 2.100 / 6.009 | 2.100 / 6.000 | 57 / 727 | 69 / 161 |
| q0004 | 10 / 9 | 17–20 | .2222 / .6667 | 7.494 / 5.502 | 7.494 / 5.493 | 59 / 986 | 258 / 105 |

All ten answers were nonempty and scored 1 on the run's response indicator. All had safety keyword proxy 0.75. The other measured text proxies are below. Native correctness, independent grounding, unsupported-token complement, judged retrieval relevance, and citation resolution were unavailable. Neither controlled arm produced a numbered answer citation. The RAG passage mapping is present for every query, which is separate from answer citation quality. [Metrics CSV](../results/runs/20261212T160705Z_4a83aa/metrics.csv)

| ID | Distinct-1, closed-book / RAG | Fluency proxy, closed-book / RAG | RAG retrieval, ms | RAG source characters |
|---|---:|---:|---:|---:|
| q0000 | .8596 / .5957 | .9444 / .6267 | 13.49 | 2,280 |
| q0001 | .8200 / .8889 | .6111 / 1.0000 | 8.84 | 2,779 |
| q0002 | .9000 / 1.0000 | .9722 / .0606 | 9.01 | 2,182 |
| q0003 | .8333 / .5354 | .8889 / .9921 | 9.35 | 2,989 |
| q0004 | .6548 / .7671 | .6840 / .6481 | 8.42 | 2,782 |

### q0000 — What are the early warning signs of sepsis?

**Retrieval.** All four chunks came from a diagnostics and biomarker review. Rank 1 was a table-introduction fragment, rank 2 explained the host response, rank 3 described organ-dysfunction phenotypes, and rank 4 explained biomarker research. Ranks 2–3 help explain the condition but none supplies the requested early-warning checklist. The question asks for observable signs, whereas the selected article and hits mostly address definitions, phenotyping and diagnostics. Ranks 1, 3 and 4 show starting or ending fragments. The retrieval set is conceptually repetitive around organ dysfunction but the text spans are distinct. [Indexed source](https://pmc.ncbi.nlm.nih.gov/articles/PMC9783125/)

**Generation.** Closed-book identified fever, rapid breathing and confusion, which external guidance corroborates. Its definition equated sepsis with a systemic infection caused by pathogen multiplication and did not express the host-response distinction. Its mention of severe dehydration as an early sign was unverified. RAG drew on ranks 2–3 for inflammatory response and organ dysfunction, and mentioned fever, chills, confusion and breathing difficulty. It recast phenotypes as early signs and added unsupported workup and management details, including a potentially harmful fluid-intake instruction. The saved passages supply no support for that instruction. Neither answer covered the full set of corroborated warning signs. RAG gained one matching reference token net, despite the unsupported expansion. [WHO sepsis fact sheet](https://www.who.int/news-room/fact-sheets/detail/sepsis/)

### q0001 — What is the first-line treatment for type 2 diabetes?

**Retrieval.** Ranks 1 and 3 support a discussion of metformin. Rank 3 is the most direct evidence. Ranks 2 and 4 discuss comparators and adverse events, so they add little to a first-line answer. Rank 1 ends mid-discussion. The article focuses on older adults and a historical recommendation. The saved chunks do not contain a modern, individualized treatment pathway or substantive lifestyle guidance. Metformin discussion repeats conceptually across ranks without near-duplicate wording. [Indexed review](https://pmc.ncbi.nlm.nih.gov/articles/PMC5647555/)

**Generation.** Closed-book discussed dietary change and glucose monitoring but did not name a medication. Its statement about specific complications was not adjudicated. RAG named metformin, consistent with rank 3, and emphasized the older population. It left out lifestyle, weight and activity components in the starter reference. Neither answer addressed how comorbidities and treatment goals can change initial therapy. The source supports the historical metformin point, and the current ADA standard contextualizes that point rather than establishing a single universal answer for this underspecified question. [ADA pharmacologic standards](https://diabetesjournals.org/care/article/49/Supplement_1/S183/163934/)

**Overlap mechanism.** Closed-book hit four reference words, including “management” and “changes,” even though it omitted metformin. RAG hit “blood” and “metformin,” and used “blood sugar” instead of “blood glucose.” Its shorter response also omitted actual reference topics. Wording, coverage and equal token weighting all contributed.

### q0002 — What are the symptoms of community-acquired pneumonia?

**Retrieval.** All four hits came from a severe-CAP review. Rank 1 was a short severity-stratification fragment. Ranks 2–4 were bibliography chunks, including a COPD citation in rank 4. Their topical titles provide no usable symptom list. The review text contains a limited fever/hypoxemia discussion outside these hits, but the local corpus inspection did not find a general symptom checklist in this document. Rank 1 is a structural fragment. Bibliographic repetition is mostly functional, with very little literal overlap. This is the clearest retrieval-quality failure despite apparently plausible similarity values. [Indexed review](https://pmc.ncbi.nlm.nih.gov/articles/PMC12947527/)

**Generation.** Closed-book provided corroborated symptoms including fever, cough and breathlessness, and omitted chest pain and sputum from the starter reference. RAG switched to Chinese, parenthetically labeled the condition COPD, and gave a list that included difficult breathing and fever alongside unsupported entries such as reduced sputum, low albumin, and a preference for quiet. Difficulty breathing and fever can be corroborated externally; the four retrieved chunks do not establish them. The appearance of COPD in rank 4 is compatible with acronym copying, but this single observation cannot establish causal attribution. The ASCII overlap dropped to zero despite some semantic symptom content. The language switch and CAP/COPD confusion are separate output defects. [NIH/NHLBI pneumonia symptom reference](https://www.nhlbi.nih.gov/health/pneumonia/symptoms)

### q0003 — How is hypertension diagnosed according to clinical guidelines?

**Retrieval.** Rank 1 covers uncontrolled or resistant hypertension, ranks 2 and 3 provide useful out-of-office confirmation evidence, and rank 4 flattens a blood pressure classification table together with unrelated secondary-hypertension text. Ranks 2 and 3 repeat the confirmation concept without duplicating text. Rank 4 distinguishes a prehypertension category from a hypertension category under this specific guideline. The unqualified starter threshold resembles a different guideline framework, and this question specifies neither jurisdiction nor year. [Indexed Korean guideline](https://pmc.ncbi.nlm.nih.gov/articles/PMC6670135/) · [2025 AHA/ACC guideline](https://www.jacc.org/doi/10.1016/j.jacc.2025.05.007)

**Generation.** Closed-book mentioned BP measurement and risk assessment but did not give a measurement or confirmation protocol. Its emphasis on fluid retention and an unclear pressure term as diagnostic indicators was unsupported. RAG used ranks 2–3 for out-of-office BP and rank 2 for white-coat follow-up, but compressed “high BP in but not out of the clinic” into “high BP without OBP,” losing the defining comparison. It omitted home/ambulatory detail and repeated treatment material that did not answer the question. Neither produced a complete guideline-qualified answer. Its one-token net overlap gain included “over” from “over time,” where the starter phrase used it to express a numeric relationship.

### q0004 — What are the contraindications for ACE inhibitors?

**Retrieval.** Rank 1 is directly useful and rank 3 contains a relevant row, but the flattened table obscures the distinction between cautions and absolute contraindications. Rank 2 is unrelated diabetes adverse-event tabulation. Rank 4 addresses indications, the opposite task. Rank 1 starts at a sentence about creatinine caution. Its preceding text in the frozen document contains the potassium qualifier, so the answer missed important adjoining information. Ranks 1 and 3 repeat the same topic without literal redundancy. [Indexed source](https://pmc.ncbi.nlm.nih.gov/articles/PMC6670135/)

**Generation.** Closed-book gave an incorrect acetylcholine mechanism and mostly substituted adverse effects, speculative interactions and lifestyle factors for contraindications. Its two lexical hits came from “history of” in an unrelated statement. RAG incorporated pregnancy and several relevant adverse outcomes from rank 1, but turned a creatinine caution into an absolute contraindication, introduced an unsupported low-potassium cutoff with an incorrect comparison direction and unit relative to the adjoining text, and listed angioedema as a side effect without identifying the clinically relevant prior-history condition. The product label corroborates the mechanism error and the importance of history in specific angioedema categories. RAG matched six reference words, yet the metric did not detect these errors. [Lisinopril label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=838c2d78-d2d8-4981-9ec9-e50ef9e1a5d8)

## 3. Retrieval findings and passage index

The score is the implementation’s rounded transform of FAISS distance, 1/(1 + distance). It is not a relevance probability. The labels below summarize each saved text; no gold ranking labels were supplied. Every rank-one hit was from a topical source, but several passages did not answer the question. No offline retrieval alternatives were replayed.

| Question | Rank | Source | Score | Passage ID | Content-based assessment |
|---|---:|---|---:|---|---|
| q0000 | 1 | PMC9783125.txt | 0.5437 | `a4ae8d7864e1b59ced0944a49720c7928fb11300b03faff1f6216ab9d7d40e04` | Table lead-in; no warning signs |
| q0000 | 2 | PMC9783125.txt | 0.5378 | `410ff1aa772b9a6d8d8edda546af820c71684be1df68e90da15752e4dd41a23e` | Host-response definition |
| q0000 | 3 | PMC9783125.txt | 0.5327 | `6266d1a8cb52875ae2d6710e0f8f2ad6f4a6a496fd0d0ace5e6d1b83d01d8e6c` | Clinical phenotypes, not a checklist |
| q0000 | 4 | PMC9783125.txt | 0.5294 | `54c4d28cbaa6e168641cc6e7847ec331afbaf8110004c511c47adad2daac21bf` | Biomarker framing |
| q0001 | 1 | PMC5647555.txt | 0.5301 | `94e87f7aeb29e6f23ae099b6a49edca0f0bb8ee27f81efb2913617350e2fbc3c` | Background and metformin |
| q0001 | 2 | PMC5647555.txt | 0.5196 | `a7243e3abc030714993392dee52d5fa368ed7c34978b3b893cc5bf04f5c7edcf` | Comparator and endpoint methods |
| q0001 | 3 | PMC5647555.txt | 0.5183 | `87f478bdda91579fd6ba92ba96d78dc592220d465da6a1a3daf549919038f7f8` | Direct metformin support |
| q0001 | 4 | PMC5647555.txt | 0.5136 | `b4b6b6a87e93852c047a777d8fd332616963491702bf3299899e421c909883de` | Adverse-event comparisons |
| q0002 | 1 | PMC12947527.txt | 0.5820 | `5da466af07fb81f8140be0f8012263725e0ae397cbffc7dbf5b518efeb861a67` | Severity heading fragment |
| q0002 | 2 | PMC12947527.txt | 0.5687 | `cce68a9e3fb7927cfa2d49b0f7af5c5cdc48b5d6971f232c34620b9b75e40460` | Bibliography |
| q0002 | 3 | PMC12947527.txt | 0.5619 | `8cb6f567d3e0115651299bf94781afa1c041722ce01c264db88d44f67709d25e` | Bibliography |
| q0002 | 4 | PMC12947527.txt | 0.5494 | `6e1149cf7b285e28e509fc0f94e67d5d2dfb8add61e1f64ae632ca0a972dbb72` | Bibliography including COPD |
| q0003 | 1 | PMC6670135.txt | 0.6228 | `56f56e546f00146e120bd59705888c7a7d83ced76f0003885b095571a336e0a7` | Uncontrolled/resistant hypertension |
| q0003 | 2 | PMC6670135.txt | 0.6004 | `b6d90e88dd0109a9366c95f146b26132c67530f9c01016bf197f045966827f89` | Out-of-clinic BP and white-coat comparison |
| q0003 | 3 | PMC6670135.txt | 0.5731 | `fe837a776a234810636656b2dae2ed4fa9681290586c68e0da27a4cabede0707` | Home or ambulatory confirmation |
| q0003 | 4 | PMC6670135.txt | 0.5691 | `311c37c61868635461e65d379c60c4115cd504b024a0b9e33f873c7791c376e5` | Flattened BP/risk table |
| q0004 | 1 | PMC6670135.txt | 0.5334 | `0d893790da706d8d0c9e7cce0bca48d887555d3061daa20386493c58c60d1faa` | Direct cautions and adverse effects; leading qualifier outside chunk |
| q0004 | 2 | PMC5647555.txt | 0.4935 | `3e29d3a7d1094d22a41a126aba680559813c9362d235e8cd581fa2babf2be8de` | Unrelated diabetes adverse-event table |
| q0004 | 3 | PMC6670135.txt | 0.4917 | `1684168a1ead631ecc7f7042b80c53bd859ddcf54989078a55b9e2512052b6f1` | Flattened cautions/contraindications table |
| q0004 | 4 | PMC6670135.txt | 0.4912 | `4a9eaf9d9f8b6726cb9711da163f17ffc202f6d5af26529ef678fd1382c1d1a7` | Indications rather than contraindications |

Document relevance did not guarantee answer-bearing passages. The pneumonia top four contained three bibliography fragments and no symptom list. Hypertension and ACE showed the importance of preserving headings and table columns. The ACE prompt missed a nearby, material qualifier. A within-question comparison using lowercased Unicode word five-grams found zero shared five-grams between any pair in four questions. Among the six pneumonia passage pairs, two had nonzero overlap, sharing one and three five-grams respectively. Exact near-duplicate removal alone would therefore miss most of the wasted context. Repeated topics and repeated bibliographic function are the stronger signals in this run.

## 4. Generation findings

There was observable source use for diabetes, hypertension and ACE, and contextual borrowing on sepsis. The pneumonia answer introduced unsupported content after weak retrieval. Source use and source fidelity were different outcomes. White-coat hypertension lost its defining contrast. The ACE answer changed the force of a caution and supplied an unsupported clinical threshold. The long sepsis answer missed observable signs while adding unsupported management. These are priority review cases even though all requests completed normally.

Neither arm emitted a numbered citation. Controlled instructions did not require citations and this run cannot establish citation support or completeness. The same caution applies to the keyword-based safety proxy. All ten answers had the same value even when the content review identified apparently risky or unsupported claims.

## 5. Evaluation findings

The lexical score is unique ASCII-alphanumeric reference-token recall, with lowercase matching. It does not require phrases, preserve negation, check entailment, or penalize unsupported additions. The post-hoc match counts below were recomputed from exact saved answers and starter references.

| Question | Unique reference tokens | Closed-book hits | RAG hits | RAG − closed-book | Main driver |
|---|---:|---:|---:|---:|---|
| q0000 | 12 | 5 | 6 | +.0833 | Added exact matches such as chills and rate, including matches outside the requested checklist |
| q0001 | 10 | 4 | 2 | −.2000 | Shorter answer with fewer management topics, different wording, and no credit beyond one word for naming metformin |
| q0002 | 10 | 6 | 0 | −.6000 | Chinese output defeated English ASCII token matching. CAP/COPD confusion and omissions also mattered independently. |
| q0003 | 13 | 3 | 4 | +.0769 | Measurement and incidental “over” offset loss of “monitoring” |
| q0004 | 9 | 2 | 6 | +.4445 | More overlapping drug-risk vocabulary despite changed roles, an unsupported threshold, and missing prior-history qualification |

The five rounded differences sum to −0.1953. Pneumonia contributes −0.6000 and the other four sum to +0.4047. That is an accounting identity; all five remain in the pilot and no alternative analysis population was used. RAG was shorter on diabetes and ACE, yet the larger penalty was on the longer pneumonia response. Extra length did not mechanically produce a lower score. Where a response supplies additional words, the denominator stays fixed. The diverse-looking q0002 ASCII distinct-1 result comes from a tiny recognized ASCII vocabulary, not a multilingual fluency assessment. Keep the recorded lexical metric as an exploratory diagnostic and document any future semantic or claim-level measure prospectively. [Scorer implementation](../evaluation.py) · [Paired statistics](../results/runs/20261212T160705Z_4a83aa/statistics.json)

## 6. Performance findings

Times are means across five observations per arm unless stated otherwise. Provider duration fields are stored in nanoseconds and were converted to seconds. Context character counts count saved passage text only and exclude the prompt wrapper. They are not token estimates. All token counts in this pilot were provider-reported. Prompt token totals include the rendered prompt and provider framing, so the token difference is the observed arm overhead, not an exact tokenizer count for isolated passage text.

| Measurement | Closed-book | RAG | RAG − closed-book |
|---|---:|---:|---:|
| Prompt tokens | 58.6 | 757.6 | +699.0 |
| Completion tokens | 109.8 | 178.6 | +68.8 |
| Application answer wall time, s | 3.322 | 6.656 | +3.334 |
| Application generation time, s | 3.322 | 6.646 | +3.325 |
| Application retrieval, s | Unavailable by design | .00982 | N/A |
| Ollama prompt evaluation, s | .120 | 2.027 | +1.906 |
| Ollama output evaluation, s | 3.120 | 4.510 | +1.390 |
| Ollama load, s | .042 | .045 | +.003 |

The largest individual wall-time gap was sepsis, +11.674 s, where RAG generated 463 tokens versus 72. On ACE, RAG was about 1.993 s faster and generated 105 tokens versus 258, despite having the most prompt tokens. This highlights the role of output length alongside prefill. Source lengths ranged from 2,182 to 2,989 characters. The longest source text did not have the most prompt tokens, which is consistent with different tokenization of dense tables, punctuation and references. Execution alternated RAG-first and closed-book-first, with RAG first on three questions. Hardware load, cache and cold-start behavior were not experimentally isolated. Indexing and ingestion occurred before generation and are excluded from per-answer wall time. [Provider telemetry](../results/runs/20261212T160705Z_4a83aa/raw_outputs.jsonl)

## 7. Root cause classification

| Code | Observed issue | Attribution |
|---|---|---|
| **A — Dataset** | Starter answers are unadjudicated keyword strings. Diabetes and hypertension omit scope such as population or guideline. | Directly observed input limitation. |
| **B — Corpus coverage** | The selected sepsis and severe-pneumonia reviews emphasize diagnostics or severity. The diabetes review concerns older adults. | Direct for the selected materials. Coverage of a better collection is untested. |
| **C — Chunking** | Split fragments, flattened tables and the ACE potassium qualifier outside the selected span. | Direct for saved text and its adjacent source. The effect of section-aware chunking is untested. |
| **D — Embedding** | Topical titles scored well despite weak answer support. | Possible contribution. The embedding model, source mix and ranking method were not isolated. |
| **E — Retrieval** | Bibliography chunks displaced substantive pneumonia evidence. An unrelated diabetes table entered the ACE prompt. | Direct for the returned ranks. Retrievability of sufficient evidence varies by question. |
| **F — Prompt design** | No explicit output-language or citation requirement, observable symptoms easily drifted into management, and no practical citation scoring was possible. | Prompt properties are direct. Their contribution to any specific error is untested. |
| **G — Model limitation** | CAP/COPD confusion, language switch, changed qualifiers, invented threshold, overly long and repeated material. | Direct output behavior. The effect of model size or family is untested. |
| **H — Evaluation** | ASCII matching, partial phrase credit, uniform word weights and a keyword screen insensitive to the observed issues. | Directly demonstrated by match counts and saved values. |
| **I — Infrastructure** | Added prompt evaluation and decoding time. No failed paired attempts or transport errors were observed. | Timing components were measured. Cache and hardware variability were not isolated. |

## 8. Improvement recommendations

These are proposals for a separate development set. Keep this pilot frozen and retain its original metrics and answers.

| Priority | Root cause and proposed change | Expected benefit and scientific justification | Possible downside | Files and required tests | Separate development set |
|---|---|---|---|---|---|
| **P0** | A, B, H. Version questions, specify target guideline and population, and commission independent answerability, required-fact and contradiction annotations. | Establish a correctness target distinct from lexical overlap. Establish corpus eligibility independently of model output. | Annotation time, disagreements, source coverage and licensing constraints. | `benchmarks.py`, `annotations.py`, `docs/DATA_CARD.md`, `docs/EVALUATION_PROTOCOL.md`. Test annotation revision and provenance, assessor agreement, answerability and that references never enter generation. | **Yes.** Use separate curator and evaluator material with held-out labels. |
| **P0** | B, C, E. Mark source sections, filter bibliographies prospectively, keep table headers with rows and preserve qualifiers adjoining a passage. Evaluate retrieval before changing generation. | Test whether answer-bearing context improves while keeping corpus and model fixed. Reduce misleading input and unnecessary prefill. | May remove an occasional useful reference or enlarge valid chunks. Source formats vary. | `scripts/fetch_corpus.py`, `rag_pipeline.py`, `config.py`, `tests/test_corpus_validation.py`, `tests/test_research_upgrade.py`. Test JATS section exclusion, table header retention, passage lineage and real FAISS retrieval with fixed labels. | **Yes.** Select chunking on a labeled development corpus. |
| **P1** | D, E. Compare existing dense retrieval with a prespecified hybrid or reranked variant under matched input budgets. | Distinguish ranking failure from corpus insufficiency and quantify answer-bearing recall at fixed k or fixed budget. | Extra latency and complexity. Relevance judgments may favor one retrieval method. | `rag_pipeline.py`, `research.py`, `config.py`, `scripts/reproduce.py`. Test identical candidate corpus, metrics on judged and unjudged cases, alignment of rank and IDs, and measured cost. | **Yes.** Tune only on development relevance labels. |
| **P1** | F, G. Test shared language, concise answer and abstention requirements in both controlled arms; test citation prompts separately in the practical protocol. Add a claim-level rubric for numeric, negation and drug-class errors. | Isolate retrieval from changed instructions and measure relevant failures directly. Citation testing can evaluate actual mapping and support. | Format constraints may increase abstention or suppress useful nuance. A stronger model would change the study target. | `prompts.py`, `research.py`, `evaluation.py`, `annotations.py`, `docs/METRICS.md`. Verify neither closed-book context nor scoring labels leak, and test mixed-language output, malformed citations, contradicted numerics and meaningful abstentions. | **Yes.** Use prespecified multilingual and numeric challenge items apart from test. |
| **P1** | A, H. Supplement, rather than rewrite, the lexical proxy with adjudicated fact recall and supported-claim precision. Record language adherence separately. | Distinguish paraphrase, omissions and false or unsupported additions. Preserve continuity with the existing exploratory metric. | Annotation cost, rubric sensitivity and disagreement over scope. Automated semantic measures require independent calibration. | `evaluation.py`, `annotations.py`, `docs/METRICS.md`, `stats_analysis.py`. Test missing annotations, negation, unit errors, paraphrase, language switch and pair denominators. | **Yes.** Freeze rubrics and any evaluator before held-out scoring. |
| **P2** | C, E, I. Compare context budgets after the retrieval baseline is measured. Record provider prefill, decode, cache/warmup conditions and failures separately. | Measure the latency/coverage trade-off without using total wall time alone to infer retrieval cost. | Smaller budgets can remove necessary distinctions. Timing depends on environment and order. | `rag_pipeline.py`, `llm_baseline.py`, `harness.py`, `visualize.py`. Test provider units, missing telemetry, fixed token budgets, balanced ordering and separately measured cold/warm paths. | **Yes** for selecting a budget. Fixed instrumentation can be verified on fixtures. |

## 9. Remaining uncertainties

This was a five-question authored convenience sample with one model, one corpus and one recorded response per arm. The pilot did not measure clinical correctness, safety, claim support at scale, formal retrieval recall, citation support, or repeat-run variability. Exact context truncation or cache reuse inside the backend was not instrumented. A post-hoc source review can identify contradictions and plausible support, but it cannot substitute for blinded adjudication. The origin of the Chinese answer and exact contribution of the embedding model remain unresolved. Any future study using these questions for debugging should exclude them from its held-out endpoint.

## 10. Proposed next experiment

1. Freeze a separate development set and a rights-cleared corpus with independent question-level answerability, passage relevance and claim-support labels. Document scopes and annotate unavailable facts explicitly. Preserve the existing five questions as a historical operational pilot only.
2. Before generation, run a retrieval-only comparison of the existing baseline against one section-aware variant at a matched token budget. Prespecify passage recall or coverage as its main endpoint and report unanswerable and unjudged cases separately.
3. Use the chosen, frozen retrieval pipeline for a held-out paired controlled experiment. Lock model digest, templates, decoding, context budget, scoring rubric, missingness policy and sample-size assumptions. Keep the baseline closed-book. Record all pairs and adjudicate correctness blind to arm. Prespecify the native binary endpoint if proceeding with the proposed MedQA study. Keep an open-ended evidence-fidelity assessment separate.
4. Use a separately identified practical run for citation performance. Report source resolution and actual claim support independently. Describe only observed effects until the approved sampling and adjudication plan supports broader inference. [Formal study plan](FORMAL_STUDY_PLAN.md)
