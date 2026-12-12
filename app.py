"""
app.py
======
Streamlit interface for exploring the two systems interactively.

**This app is an exploration tool, not the experiment.** Reportable numbers come from
``scripts/reproduce.py``, which records a manifest, a seed and a full provenance trail.
Anything computed here is a single ad-hoc observation and is labelled as such throughout
the UI — the dashboard reads recorded runs but cannot create one.

Changes made during the audit:

- Uploads are sanitized and written to a private temporary directory (``file_utils``).
  The previous code joined an attacker-controlled filename onto a hardcoded ``/tmp``.
- The comparison page retrieves evidence once and scores **both** answers against it,
  matching the offline protocol instead of contradicting it.
- Metrics with no input render as "not measured" rather than as a plausible number. The
  previous version called ``evaluate_*`` without a reference answer, which returned the
  paper's own headline values (0.72 / 0.88) on every comparison.
- The dashboard browses ``results/runs/<run_id>/`` instead of one shared CSV, and the
  "save this comparison" button is gone: ad-hoc observations no longer enter the record.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config
from file_utils import safe_join, temporary_upload_dir
from logging_utils import get_logger
from research import fingerprint

logger = get_logger(__name__)

st.set_page_config(page_title="Healthcare RAG vs. LLM Research", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner=False)
def get_baseline_llm():
    from llm_baseline import BaselineLLM

    return BaselineLLM()


@st.cache_resource(show_spinner=False)
def get_rag_pipeline():
    from rag_pipeline import RAGPipeline

    return RAGPipeline()


def vectorstore_exists() -> bool:
    return (config.VECTORSTORE_DIR / f"{config.RETRIEVAL_CONFIG.index_name}.json").exists()


def fmt_metric(value) -> str:
    """Render a metric, making missingness visible rather than numeric."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "not measured"
    return f"{value:.3f}"


def list_runs() -> list[str]:
    if not config.RUNS_DIR.exists():
        return []
    return sorted(
        (
            p.name
            for p in config.RUNS_DIR.iterdir()
            if p.is_dir()
            and not p.is_symlink()
            and ((p / "run_status.json").exists() or (p / "metrics.csv").exists())
        ),
        reverse=True,
    )


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🩺 Healthcare RAG Research")
st.sidebar.caption("Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI")
page = st.sidebar.radio(
    "Navigate",
    ["📄 Corpus", "❓ Ask Questions", "⚖️ Compare LLM vs RAG", "📊 Run Dashboard"],
)
st.sidebar.divider()
st.sidebar.markdown(
    f"**Backend:** `{config.MODEL_CONFIG.backend}`  \n"
    f"**Generator:** `{config.MODEL_CONFIG.ollama_model_name if config.MODEL_CONFIG.backend == 'ollama' else config.MODEL_CONFIG.model_id}`  \n"
    f"**Embeddings:** `{config.EMBEDDING_CONFIG.model_name}`  \n"
    f"**Generation top-k:** `{config.RETRIEVAL_CONFIG.top_k}`"
)
st.sidebar.divider()
st.sidebar.warning("Research tool only — not medical advice, and not a certified medical device.")
st.sidebar.info(
    "Numbers shown here are ad-hoc and are **not** recorded as results. "
    "Use `python scripts/reproduce.py` for a run with a manifest."
)


# --------------------------------------------------------------------------- #
# Page 1: Corpus
# --------------------------------------------------------------------------- #
if page == "📄 Corpus":
    st.title("📄 Corpus")
    st.write(
        "Upload medical documents to build the retrieval knowledge base, or build a "
        "reproducible corpus from PubMed Central with "
        "`python scripts/fetch_corpus.py --sample`."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF or text file(s)", type=["pdf", "txt"], accept_multiple_files=True
    )
    keep_copy = st.checkbox(
        f"Keep a copy in {config.SAMPLE_PAPERS_DIR.name}/",
        value=False,
        help="The index stores passage text even when the original upload is discarded.",
    )

    if uploaded_files and (
        len(uploaded_files) > 20 or sum(f.size for f in uploaded_files) > 20_000_000
    ):
        st.error("Upload at most 20 files and 20 MB per ingestion.")
        st.stop()
    if st.button("🔄 Ingest", type="primary", disabled=not uploaded_files):
        with temporary_upload_dir() as staging:
            saved_paths = []
            for uploaded in uploaded_files:
                suffix = ".txt" if uploaded.name.lower().endswith(".txt") else ".pdf"
                # Filename is untrusted: sanitize, then verify containment.
                staged = safe_join(staging, uploaded.name, default_suffix=suffix)
                if staged.exists():
                    st.error("Two uploads resolve to the same filename.")
                    st.stop()
                staged.write_bytes(uploaded.getbuffer())
                if keep_copy:
                    destination = safe_join(
                        config.SAMPLE_PAPERS_DIR, uploaded.name, default_suffix=suffix
                    )
                    try:
                        with destination.open("xb") as stream:
                            stream.write(staged.read_bytes())
                    except FileExistsError:
                        st.error(
                            "A corpus file has this name. Rename the upload or keep it temporary."
                        )
                        st.stop()
                    saved_paths.append(str(destination))
                else:
                    saved_paths.append(str(staged))
                if staged.name != uploaded.name:
                    st.caption(f"`{uploaded.name}` was sanitized to `{staged.name}`.")

            with st.spinner("Chunking → embedding → indexing…"):
                try:
                    get_rag_pipeline().ingest_documents(saved_paths, persist=True)
                    st.success(f"Ingested {len(saved_paths)} document(s).")
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Ingestion failed")
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.subheader("Current corpus")
    documents = sorted(
        [*config.SAMPLE_PAPERS_DIR.glob("*.pdf"), *config.SAMPLE_PAPERS_DIR.glob("*.txt")]
    )
    if documents:
        st.write(f"**{len(documents)} document(s)**")
        for path in documents:
            st.markdown(f"- `{path.name}`")
    else:
        st.info("No documents yet. Upload above, or run `scripts/fetch_corpus.py --sample`.")

    manifest_path = config.SAMPLE_PAPERS_DIR / "corpus_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        st.success(
            f"Corpus manifest present: {manifest['n_documents']} document(s) with "
            f"recorded licences and SHA-256 checksums."
        )
        with st.expander("View corpus provenance"):
            st.dataframe(pd.DataFrame(manifest["documents"]), use_container_width=True)
    elif documents:
        st.warning(
            "No `corpus_manifest.json`. Manually added documents carry no recorded "
            "provenance, so runs using them cannot be fully traced."
        )

    st.write(
        f"**Vector store:** {'✅ index on disk' if vectorstore_exists() else '⚠️ not built yet'}"
    )


# --------------------------------------------------------------------------- #
# Page 2: Ask Questions
# --------------------------------------------------------------------------- #
elif page == "❓ Ask Questions":
    st.title("❓ Ask a Healthcare Question")
    system_choice = st.radio(
        "System",
        ["Baseline LLM (no retrieval)", "RAG (retrieval-augmented)"],
        horizontal=True,
    )
    question = st.text_area(
        "Your question", height=100, placeholder="e.g. What are the early warning signs of sepsis?"
    )

    if st.button("🚀 Get Answer", type="primary", disabled=not question.strip()):
        from llm_baseline import LLMBackendError

        if system_choice.startswith("Baseline"):
            with st.spinner("Generating…"):
                try:
                    result = get_baseline_llm().answer(question)
                    st.markdown("### Answer")
                    st.write(result.answer)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Latency", f"{result.latency_seconds:.2f}s")
                    c2.metric("Tokens (est.)", result.total_tokens)
                    c3.metric("Retrieval", "none")
                except LLMBackendError as exc:
                    st.error(f"LLM backend unavailable: {exc}")
        elif not vectorstore_exists():
            st.warning("No index found. Build the corpus first on the Corpus page.")
        else:
            with st.spinner("Retrieving and generating…"):
                try:
                    rag = get_rag_pipeline()
                    if rag._vectorstore is None:
                        rag.load_vectorstore()
                    result = rag.answer(question)
                    st.markdown("### Answer")
                    st.write(result.answer)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Latency", f"{result.latency_seconds:.2f}s")
                    c2.metric("Tokens (est.)", result.total_tokens)
                    c3.metric("Chunks retrieved", len(result.retrieved_chunks))
                    with st.expander("📚 Retrieved sources"):
                        for i, chunk in enumerate(result.retrieved_chunks, start=1):
                            st.markdown(
                                f"**[Source {i}]** `{chunk.source}` "
                                f"(page {chunk.page}, score {chunk.score})"
                            )
                            st.caption(chunk.text[:400] + ("…" if len(chunk.text) > 400 else ""))
                except Exception as exc:  # noqa: BLE001
                    logger.exception("RAG generation failed")
                    st.error(f"RAG pipeline error: {exc}")


# --------------------------------------------------------------------------- #
# Page 3: Compare
# --------------------------------------------------------------------------- #
elif page == "⚖️ Compare LLM vs RAG":
    st.title("⚖️ Compare LLM vs RAG")
    st.caption(
        "Both answers are scored against the **same** evidence, retrieved once for the "
        "question. The baseline never sees that evidence while generating — this mirrors "
        "the offline protocol in `docs/EVALUATION_PROTOCOL.md`."
    )

    question = st.text_area(
        "Question",
        height=100,
        placeholder="e.g. What is the first-line treatment for type 2 diabetes?",
    )
    reference = st.text_input(
        "Reference answer (optional)",
        help="Without a reference, reference-based metrics are reported as "
        "'not measured' — they are never estimated.",
    )

    evidence = st.text_area("Independent reference evidence (optional)")
    if st.button("⚔️ Run Comparison", type="primary", disabled=not question.strip()):
        from evaluation import score_answer
        from llm_baseline import LLMBackendError
        from rag_pipeline import VectorStoreError

        evidence_texts = [evidence.strip()] if evidence.strip() else None
        rag = get_rag_pipeline() if vectorstore_exists() else None
        if rag is not None and rag._vectorstore is None:
            try:
                rag.load_vectorstore()
            except VectorStoreError:
                st.warning("The selected index is unavailable. Rebuild it from source documents.")
                rag = None

        col_llm, col_rag = st.columns(2)
        llm_score = rag_score = None

        with col_llm:
            st.subheader("🤖 Baseline LLM")
            try:
                llm_result = get_baseline_llm().answer(question)
                st.text(llm_result.answer)
                llm_score = score_answer(
                    run_id="interactive",
                    question_id="interactive",
                    question=question,
                    system="LLM",
                    answer=llm_result.answer,
                    evidence=evidence_texts,
                    reference_answer=reference or None,
                    latency_seconds=llm_result.latency_seconds,
                    prompt_tokens=llm_result.prompt_tokens,
                    completion_tokens=llm_result.completion_tokens,
                )
            except LLMBackendError as exc:
                st.error(f"Unavailable: {exc}")

        with col_rag:
            st.subheader("📚 RAG System")
            if rag is None:
                st.warning("No index; RAG arm not run.")
            else:
                try:
                    rag_result = rag.answer(question)
                    st.text(rag_result.answer)
                    with st.expander("Retrieved passages and citation mapping"):
                        for rank, passage in enumerate(rag_result.retrieved_chunks, 1):
                            st.text(f"Source {rank} · {passage.source} · score {passage.score:.4f}")
                            st.text(passage.text)
                    rag_score = score_answer(
                        run_id="interactive",
                        question_id="interactive",
                        question=question,
                        system="RAG",
                        answer=rag_result.answer,
                        evidence=evidence_texts,
                        reference_answer=reference or None,
                        retrieved_sources=rag_result.source_list,
                        latency_seconds=rag_result.latency_seconds,
                        prompt_tokens=rag_result.prompt_tokens,
                        completion_tokens=rag_result.completion_tokens,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.exception("RAG comparison failed")
                    st.error(f"RAG error: {exc}")

        if llm_score and rag_score:
            st.divider()
            st.subheader("Single-question metrics")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "System": s.system,
                            "lexical_overlap_proxy": fmt_metric(s.lexical_overlap_proxy),
                            "evidence_grounding_proxy": fmt_metric(s.evidence_grounding_proxy),
                            "ungrounded_token_ratio": fmt_metric(s.ungrounded_token_ratio),
                            "safety_keyword_proxy": fmt_metric(s.safety_keyword_proxy),
                            "latency_s": fmt_metric(s.latency_seconds),
                            "tokens": s.total_tokens,
                        }
                        for s in (llm_score, rag_score)
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.info(
                "**One question is not a result.** These values are not saved and support "
                "no comparative claim. Metrics ending in `_proxy` measure surface overlap, "
                "not correctness — see `docs/METRICS.md`."
            )


# --------------------------------------------------------------------------- #
# Page 4: Run Dashboard
# --------------------------------------------------------------------------- #
elif page == "📊 Run Dashboard":
    st.title("📊 Run Dashboard")
    runs = list_runs()

    if not runs:
        st.info(
            "No recorded runs yet.\n\n"
            "Produce one with:\n\n"
            "```bash\npython scripts/fetch_corpus.py --sample\n"
            "python scripts/reproduce.py --check\npython scripts/reproduce.py\n```"
        )
        st.caption(
            "This dashboard only reads runs created by the reproduction script, so every "
            "number it displays has a manifest behind it."
        )
    else:
        run_id = st.selectbox("Run", runs)
        paths = config.run_paths(run_id)

        from run_artifacts import read_jsonl

        status_path = paths["dir"] / "run_status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            st.caption(
                f"Status: {status['status']} · Experiment: {status['experiment']} · Dataset: {status['dataset']}"
            )
            if status.get("fixture"):
                st.warning("Synthetic test fixture. These outputs are not research evidence.")
            ledger = read_jsonl(paths["dir"] / "attempts.jsonl")
            latest = {(row["question_id"], row["arm"]): row for row in ledger}
            if latest:
                failures = sum(
                    row["status"] in {"failed", "unscorable", "aborted"} for row in latest.values()
                )
                st.caption(
                    f"Attempts recorded: {len(latest)} · Failed, unscorable, or aborted: {failures}"
                )
                with st.expander("Attempt status by question and arm"):
                    st.dataframe(pd.DataFrame(latest.values()), hide_index=True)
            choices = read_jsonl(paths["dir"] / "context_selection.jsonl")
            if choices:
                with st.expander("Context decisions"):
                    st.dataframe(pd.DataFrame(choices), hide_index=True)
            outputs = read_jsonl(paths["dir"] / "raw_outputs.jsonl")
            diagnostics = [
                {
                    key: row.get(key)
                    for key in (
                        "question_id",
                        "arm",
                        "answer_flags",
                        "native_validation",
                        "parsed_label",
                        "context_units",
                        "context_unit",
                        "stage_timings",
                    )
                }
                for row in outputs
                if "answer_flags" in row
            ]
            if diagnostics:
                with st.expander("Language, answer format, and context budget"):
                    st.dataframe(pd.DataFrame(diagnostics), hide_index=True)
            passages = read_jsonl(paths["dir"] / "retrieval_records.jsonl")
            if passages:
                with st.expander("Retrieval and citation records"):
                    st.dataframe(pd.DataFrame(passages), hide_index=True)
        else:
            st.warning("Legacy run. No durable status is available.")

        manifest_path = paths["manifest"]
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            details = manifest.get("details", {})
            category = {
                "development": "Development ablation",
                "output_format": "Output-contract development",
                "exploratory": "Exploratory",
                "post_hoc": "Post hoc",
                "confirmatory": "Confirmatory",
            }.get(details.get("run_kind"), "Historical pilot / validation")
            if details.get("run_kind") == "output_format" and not details.get(
                "retrieval_query_policy"
            ):
                category = "Output-contract development · Preliminary mixed retrieval queries"
            st.caption(f"{category} · Configuration {details.get('ablation') or '—'}")
            if policy := details.get("preprocessing_policy"):
                st.caption(
                    f"Preprocessing: {policy.get('mode')} · Top-k: {details.get('retrieval_k')}"
                )
                st.json(details.get("context_policy", {}), expanded=False)
            native_path = paths["dir"] / "native_summary.json"
            checksums_path = paths["dir"] / "artifact_checksums.json"
            if details.get("native_contract") and native_path.exists() and checksums_path.exists():
                checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
                if native_path.is_symlink() or checksums.get(native_path.name) != fingerprint(
                    native_path
                ):
                    st.warning("Native output summary failed checksum verification.")
                else:
                    native_summary = json.loads(native_path.read_text(encoding="utf-8"))
                    columns = {
                        "first_attempt_execution_success": "Execution",
                        "first_attempt_format_compliance": "Valid format",
                        "strict_native_correctness": "Strict correctness",
                        "conditional_correctness": "Correct among valid",
                        "valid_answer_coverage": "Valid answer coverage",
                    }
                    st.subheader(f"Native outcomes · {details['native_contract']}")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Arm": arm,
                                    "Selected": values["selected"],
                                    **{
                                        label: f"{values[key][0]}/{values[key][1]}"
                                        for key, label in columns.items()
                                    },
                                    "Invalid": values["invalid_outputs"],
                                    "Abstentions": values["abstentions"],
                                    "Infrastructure failures": values["infrastructure_failures"],
                                    "Unscorable": values["unscorable"],
                                }
                                for arm, values in native_summary.items()
                            ]
                        ),
                        hide_index=True,
                    )
                    st.caption(
                        "Each cell shows numerator/denominator. A zero denominator means the rate is undefined."
                    )
            if preprocessing := details.get("corpus_preprocessing"):
                with st.expander("Corpus preprocessing and excluded sections"):
                    st.dataframe(pd.DataFrame(preprocessing), hide_index=True)
            plan = details.get("development_plan_sha256")
            if plan and details.get("run_kind") == "development":
                siblings = []
                for candidate in runs:
                    directory = config.run_paths(candidate)["dir"]
                    candidate_manifest = directory / "manifest.json"
                    if (
                        not candidate_manifest.is_file()
                        or not (directory / "artifact_checksums.json").is_file()
                    ):
                        continue
                    candidate_details = json.loads(
                        candidate_manifest.read_text(encoding="utf-8")
                    ).get("details", {})
                    if candidate_details.get("development_plan_sha256") == plan:
                        siblings.append(directory)
                if len(siblings) > 1:
                    from scripts.summarize_development import summarize

                    with st.expander("Development ablation comparison"):
                        try:
                            comparison = summarize(siblings)
                        except (OSError, ValueError, KeyError) as exc:
                            st.warning(
                                f"Could not compare the saved ablations ({type(exc).__name__})."
                            )
                        else:
                            observations = pd.DataFrame(
                                [
                                    {
                                        "Ablation": variant,
                                        "RAG correct": row["RAG"]["correct"],
                                        "RAG scored": row["RAG"]["n_scored"],
                                        "Closed-book correct": row["LLM"]["correct"],
                                        "Closed-book scored": row["LLM"]["n_scored"],
                                        "RAG prompt tokens": row["RAG"]["mean_prompt_tokens"],
                                        "RAG wall seconds": row["RAG"]["mean_wall_s"],
                                    }
                                    for variant, row in comparison.items()
                                ]
                            ).set_index("Ablation")
                            st.dataframe(observations)
                            st.bar_chart(observations[["RAG prompt tokens"]])
                            st.caption(
                                "Observed development runs sharing the same frozen plan. These are not held-out results."
                            )
            st.subheader("Provenance")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Questions", manifest.get("dataset_num_questions") or "—")
            seed = manifest.get("random_seed")
            c2.metric("Seed", seed if seed is not None else "—")
            c3.metric("Backend", manifest.get("llm_backend") or "—")
            c4.metric("Judge used", str(manifest.get("use_llm_judge")))
            commit = manifest.get("git_commit")
            st.caption(
                f"commit `{(commit or 'not recorded')[:12]}`"
                f"{' (dirty tree)' if manifest.get('git_dirty') else ''} · "
                f"model `{manifest.get('llm_model')}` · "
                f"embeddings `{manifest.get('embedding_model')}`"
            )
            for note in manifest.get("notes", []):
                st.warning(note)
            with st.expander("Full manifest"):
                st.json(manifest)
        else:
            st.error("This run has no manifest.json; its provenance is unknown.")

        if not paths["metrics_csv"].exists():
            st.info("No scored outputs are available for this run.")
            st.stop()
        frame = pd.read_csv(paths["metrics_csv"])
        st.subheader(f"Metrics — {len(frame)} scored answer(s)")
        from evaluation import aggregate_by_system

        st.dataframe(aggregate_by_system(frame), use_container_width=True)
        st.caption(
            "`*__n` columns give the count behind each mean. A metric with n=0 was "
            "not measured — it is not a zero."
        )

        if paths["statistics_json"].exists():
            st.subheader("Paired statistics")
            stats_payload = json.loads(paths["statistics_json"].read_text(encoding="utf-8"))
            rows = [
                {
                    "metric": c["metric"],
                    "n": c["n_valid_pairs"],
                    "mean_diff": c["mean_difference"],
                    "ci": (
                        f"[{c['ci_lower']:+.3f}, {c['ci_upper']:+.3f}]"
                        if c["ci_lower"] is not None
                        else "—"
                    ),
                    "wilcoxon_p": c["wilcoxon_p_value"],
                    "cohens_dz": c["cohens_dz"],
                    "mcnemar_p": c.get("mcnemar_p_value"),
                    "holm_p": c.get("holm_p_value"),
                    "rank_biserial_r": c.get("rank_biserial_r"),
                }
                for c in stats_payload["comparisons"]
                if c["n_valid_pairs"] > 0
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption(
                "Power is unassessed. Review the paired sample, exclusions, and target effect."
            )

        plots_dir = paths["plots"]
        if plots_dir.exists():
            charts = sorted(plots_dir.glob("*.png"))
            if charts:
                st.subheader("Figures")
                for chunk_start in range(0, len(charts), 3):
                    for column, chart in zip(
                        st.columns(3), charts[chunk_start : chunk_start + 3], strict=False
                    ):
                        column.image(str(chart), caption=chart.stem, use_container_width=True)

        with st.expander("Raw rows"):
            st.dataframe(frame, use_container_width=True)
