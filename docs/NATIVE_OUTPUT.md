# Native classification output

Use controlled mode with a dataset adapter that supplies an official decision and public label options. PubMedQA supports `yes`, `no` and `maybe`. MedQA supplies option keys per question. BioASQ remains open-ended under the current protocol.

| Contract | Generation request | Validation |
| --- | --- | --- |
| `label-v1` | Ask for one public label. | Trim surrounding whitespace and case-fold the whole output. Accept one matching label. Punctuation, explanation and multiple labels are invalid. |
| `schema-v1` | Ask for a single JSON object. Ollama receives a schema whose only key is `answer`, an enum of the public options. | Parse the entire final answer. Require one literal `answer` key and one exact, case-sensitive allowed string. Reject duplicate keys, fences, extra fields, trailing text and incomplete JSON. |

Both arms share the contract, public options, model, seed, decoding parameters and one attempt. RAG retrieves on the original question text and appends passages to the generation prompt. Official labels are used by scoring only. A provider finish reason of `length` is recorded as a diagnostic. Format validation checks the complete visible string independently of that reason.

The local Ollama 0.23.0 probe verified `schema-v1` for cached DeepSeek-R1 1.5B with `think:false`. Other model, server or template combinations require capability validation before experiments. Ollama final text is extracted from `message.content`; separate `message.thinking` is retained only when returned and retention is authorized. No heuristic searches reasoning or answer prose for a convenient label. With `--retain-inputs`, local native runs keep the parsed provider response object, original final text, reasoning if present, parsed label, extraction policy and parser version alongside the prompts and scoring inputs. Provider `eval_count` is a completion counter, with no independent final-text or reasoning token allocation inferred. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Numerators and denominators

| Measure | Numerator | Denominator |
| --- | --- | --- |
| Execution success | Provider returned a usable response including an empty final field | Selected first attempts |
| First-attempt compliance and valid answer coverage | Valid native labels | Selected first attempts |
| Format compliance among executed | Valid native labels | Executed first attempts |
| Strict correctness | Valid labels equal to the official label | Scorable nonempty first outputs, including invalid formats and explicit abstentions as zero |
| Conditional correctness | Valid labels equal to the official label | Valid scored labels |
| Nonempty coverage | Valid, invalid, or explicit abstention final outputs | Selected first attempts |

The exact token `ABSTAIN` is an explicit abstention. An explanatory refusal remains an invalid format. Empty answers and infrastructure failures have their own counts and are unscorable, as are attempts without completed scoring. A denominator of zero means undefined. The raw attempt ledger preserves gate outcomes and there are no retries in this protocol. Conditional correctness describes a selected subset.

The measures assess execution, response syntax and agreement with dataset annotations. They do not measure evidence support or clinical validity. For a small development set, report the raw counts and keep any sample acceptance threshold separate from a population reliability claim. Historical scores and artifacts retain their original methodology.

~~~bash
python scripts/reproduce.py --experiment controlled --dataset pubmedqa --task native \
  --dataset-path /path/to/authorized-input.json --split YOUR_SPLIT --revision YOUR_REVISION \
  --corpus-dir /path/to/rights-cleared-corpus --native-contract schema-v1 --no-thinking
~~~
