# Reproducibility

Use Python 3.11 or later for the retrieval extras. Install the base/dev/integration extras for offline verification. The core extra is needed for actual sentence-transformer embeddings. Install the app extra for figures and Streamlit. Use a clean independent checkout when available. A snapshot records executable file hashes and omits an unrelated parent Git commit.

- `python scripts/reproduce.py --check` validates local configuration and dataset. No backend call is made.
- `--check-environment` additionally checks local retrieval packages and corpus. `--check-backend` queries Ollama metadata. `--probe-generation` explicitly generates one response.
- Use `--dataset-path`, `--split`, `--revision`, `--experiment`, `--task`, `--seed`, and optionally `--limit` to define the experiment. For licensed references, specify `--annotations`. Use a fresh output directory for independent runs.
- `--inspect RUN_ID` inspects state and attempt records. `--report RUN_ID` validates saved inputs and regenerates reports without loading an embedding or generation model. Use `--no-figures` when matplotlib is unavailable.

The run directory contains a manifest, status, append-only attempts, and available raw answers, retrieval and judge records, metrics, paired statistics, reports and artifact hashes. Scoring text and passages are retained only with `--retain-inputs`. Raw answers can quote inputs and should remain local until reviewed. Hashes check integrity within the package; they do not authenticate its contents. A partial or failed attempt remains visible and missing observations are never assigned zeros.

Model identifiers, optional configured revisions, available Ollama digests, prompt and rendered-input hashes, environment versions, file hashes, selected IDs, and the seed are recorded. Backend and hardware determinism remain conditional. Report regeneration uses recorded scores, so it does not recreate human review or scores whose required inputs could not be retained. A supplied corpus manifest is checked against the actual file set.

Docker can build an isolated deployment and supports a host Ollama server when configured. Mount a rights-cleared input directory and a separate location for private run outputs. Confirm the backend tag and hardware configuration before executing a genuine run.

When licensed inputs were retained, `--rescore RUN_ID` verifies the saved inputs and writes a separate objective rescoring CSV. It does not overwrite the original metrics, repeat a judge call, or recompute timing. Hugging Face chat requests use the provider router. Its protocol does not apply local repetition penalty, model revision or seed options. [Hugging Face chat API](https://huggingface.co/docs/inference-providers/en/tasks/chat-completion)

For the tested macOS arm64 Python 3.11 offline environment, install with `python -m pip install -c constraints/offline-macos-arm64-py311.txt -e '.[dev,integration,app]'`. The constraints cover the offline test and visualization environment. Pin actual generation weights, embeddings, runtime libraries and dataset revisions separately for each formal run.

The verified local Ollama pilot used `--no-thinking` for both arms, seed 42, zero temperature, a 512-token output cap, and a pinned cached MiniLM revision. Opt-in licensed retention includes exact rendered prompts. Controlled pilot outcomes and artifact checks are documented in the [final validation report](FINAL_VALIDATION_REPORT.md).

To compare the four saved native-label development runs without generation or artifact writes:

~~~bash
python scripts/summarize_development.py \
  results/runs/20261212T175805Z_73809c results/runs/20261212T175822Z_cf843a \
  results/runs/20261212T175836Z_2daa51 results/runs/20261212T175849Z_4a7883
~~~

The source plan and exact local corpus are outside Git in `.local-validation/development/`. Do not rerun a historical run under its ID. The Git-tracked development report records the source revision, plan provenance, run IDs and aggregate observations.
