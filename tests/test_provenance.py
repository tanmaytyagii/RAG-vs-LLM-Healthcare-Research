"""Tests for run manifests and seeding."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

import config
from provenance import (
    build_manifest,
    load_manifest,
    new_run_id,
    package_versions,
    seed_everything,
)


class TestSeeding:
    def test_seed_is_actually_applied_to_python_random(self):
        seed_everything(42)
        first = [random.random() for _ in range(5)]
        seed_everything(42)
        assert [random.random() for _ in range(5)] == first

    def test_seed_is_actually_applied_to_numpy(self):
        seed_everything(42)
        first = np.random.rand(5).tolist()
        seed_everything(42)
        assert np.random.rand(5).tolist() == first

    def test_returns_the_seed_used(self):
        assert seed_everything(7) == 7

    def test_defaults_to_configured_seed(self):
        assert seed_everything() == config.EVALUATION_CONFIG.random_seed

    def test_config_seed_is_wired_up_not_decorative(self):
        """The pre-audit config defined random_seed=42 and never read it."""
        seed_everything()
        first = random.random()
        seed_everything()
        assert random.random() == first


class TestManifest:
    def test_manifest_records_environment(self):
        manifest = build_manifest(new_run_id(), seed=42)
        assert manifest.python_version
        assert manifest.platform
        assert manifest.random_seed == 42
        assert manifest.llm_backend == config.MODEL_CONFIG.backend
        assert manifest.embedding_model == config.EMBEDDING_CONFIG.model_name
        assert manifest.chunk_size == config.CHUNKING_CONFIG.chunk_size

    def test_unrecorded_fields_are_null_not_guessed(self):
        manifest = build_manifest(new_run_id())
        payload = json.loads(manifest.to_json())
        # Nothing was passed for these, so they must be null — never "unknown".
        for field_name in ("dataset_name", "corpus_id", "judge_model"):
            assert payload[field_name] is None

    def test_absent_packages_recorded_as_null(self):
        versions = package_versions(("numpy", "definitely-not-a-real-package"))
        assert versions["numpy"] is not None
        assert versions["definitely-not-a-real-package"] is None

    def test_manifest_round_trips(self, tmp_path):
        run_id = new_run_id()
        manifest = build_manifest(run_id, seed=42, dataset_name="starter", dataset_num_questions=10)
        manifest.write(tmp_path)
        loaded = load_manifest(tmp_path)
        assert loaded["run_id"] == run_id
        assert loaded["dataset_name"] == "starter"
        assert loaded["dataset_num_questions"] == 10

    def test_missing_manifest_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_manifest(tmp_path)

    def test_git_state_is_captured_or_explicitly_null(self):
        manifest = build_manifest(new_run_id())
        assert manifest.git_commit is None or len(manifest.git_commit) == 40
        assert manifest.git_dirty in (True, False, None)

    def test_command_is_recorded(self):
        manifest = build_manifest(new_run_id(), command="python scripts/reproduce.py")
        assert manifest.command == "python scripts/reproduce.py"


class TestManifestRecordsActualConfig:
    """Regression: the manifest must describe the run, not the module defaults.

    Found in the forensic review. `BaselineLLM` and `RAGPipeline` accept per-instance
    config overrides, but `build_manifest` read `config.MODEL_CONFIG` et al. directly, so
    a run with a custom model recorded the default model name. A manifest that
    confidently states the wrong model is worse than one that records nothing.
    """

    def test_supplied_config_overrides_module_defaults(self):
        custom_model = config.ModelConfig(
            model_id="CUSTOM-MODEL", temperature=0.99, backend="hf_inference"
        )
        custom_retrieval = config.RetrievalConfig(top_k=99, evidence_top_k=42)
        custom_chunking = config.ChunkingConfig(chunk_size=4321, chunk_overlap=21)
        custom_embedding = config.EmbeddingConfig(model_name="CUSTOM-EMBEDDER")

        manifest = build_manifest(
            new_run_id(),
            model_config=custom_model,
            retrieval_config=custom_retrieval,
            chunking_config=custom_chunking,
            embedding_config=custom_embedding,
        )

        assert manifest.llm_model == "CUSTOM-MODEL"
        assert manifest.temperature == 0.99
        assert manifest.llm_backend == "hf_inference"
        assert manifest.generation_top_k == 99
        assert manifest.evidence_top_k == 42
        assert manifest.chunk_size == 4321
        assert manifest.embedding_model == "CUSTOM-EMBEDDER"

    def test_observed_config_is_labelled_as_such(self):
        observed = build_manifest(new_run_id(), model_config=config.ModelConfig())
        assert observed.config_source == "observed from live objects"

    def test_fallback_to_defaults_is_labelled_honestly(self):
        """Omitting the configs is allowed, but the manifest must admit it guessed."""
        assumed = build_manifest(new_run_id())
        assert assumed.config_source == "module defaults"

    def test_harness_captures_live_config(self):
        """The sanctioned path must hand the real objects to the manifest."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from conftest import FakeLLM
        from test_harness import StubRAG

        from harness import QuestionItem, run_paired_experiment

        llm = FakeLLM()
        # backend is set explicitly: for the ollama backend the effective model name is
        # `ollama_model_name`, not `model_id`, and the manifest correctly reflects that.
        llm.cfg = config.ModelConfig(
            model_id="RUNTIME-MODEL", temperature=0.05, backend="hf_inference"
        )
        rag = StubRAG(generator=llm)
        rag.retrieval_cfg = config.RetrievalConfig(top_k=7, evidence_top_k=11)
        rag.chunk_cfg = config.ChunkingConfig(chunk_size=1234)
        rag.embed_cfg = config.EmbeddingConfig(model_name="RUNTIME-EMBEDDER")

        outcome = run_paired_experiment(
            [QuestionItem("q0", "A question?")], run_id="r", llm=llm, rag=rag
        )
        assert outcome.model_config.model_id == "RUNTIME-MODEL"
        assert outcome.retrieval_config.evidence_top_k == 11

        manifest = build_manifest(
            new_run_id(),
            model_config=outcome.model_config,
            embedding_config=outcome.embedding_config,
            chunking_config=outcome.chunking_config,
            retrieval_config=outcome.retrieval_config,
        )
        assert manifest.llm_model == "RUNTIME-MODEL"
        assert manifest.generation_top_k == 7
        assert manifest.chunk_size == 1234
        assert manifest.embedding_model == "RUNTIME-EMBEDDER"


class TestEffectiveModelNameSelection:
    """The manifest must record the model that the chosen backend actually uses."""

    def test_ollama_backend_records_the_ollama_tag(self):
        manifest = build_manifest(
            new_run_id(),
            model_config=config.ModelConfig(
                backend="ollama", model_id="IGNORED-HF-ID", ollama_model_name="llama3:tag"
            ),
        )
        assert manifest.llm_model == "llama3:tag"

    def test_hf_backend_records_the_repo_id(self):
        manifest = build_manifest(
            new_run_id(),
            model_config=config.ModelConfig(
                backend="hf_inference", model_id="org/model", ollama_model_name="IGNORED"
            ),
        )
        assert manifest.llm_model == "org/model"
