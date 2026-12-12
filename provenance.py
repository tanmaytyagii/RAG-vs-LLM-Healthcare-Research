"""
provenance.py
=============
Run identity, determinism, and run manifests.

Every evaluation run in this repository is identified by a ``run_id`` and writes a
``manifest.json`` recording the exact conditions that produced its numbers. The design
goal is stated in the audit: *a reviewer should be able to inspect the code and determine
exactly where every reported number came from.*

Two rules are enforced throughout this module:

1. **Never claim a field is known if it was not recorded.** Fields that cannot be
   determined in the current environment are serialized as ``null``, never as a plausible
   default. A manifest that says ``"git_commit": null`` is honest; one that says
   ``"git_commit": "unknown"`` invites a reader to treat a string as a commit.
2. **Never invent provenance.** Nothing in this module derives a value from anything other
   than the live environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import secrets
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from logging_utils import get_logger
from research import fingerprint
from run_artifacts import atomic_json

logger = get_logger(__name__)

# Packages whose versions materially affect results and are therefore recorded.
_TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "langchain",
    "langchain-community",
    "langchain-huggingface",
    "langchain-text-splitters",
    "sentence-transformers",
    "faiss-cpu",
    "transformers",
    "torch",
    "streamlit",
    "matplotlib",
    "pypdf",
    "requests",
)


# --------------------------------------------------------------------------- #
# Run identity
# --------------------------------------------------------------------------- #
def new_run_id() -> str:
    """Generate a run identifier of the form ``20260918T223000Z_a1b2c3``.

    The timestamp prefix makes runs sort chronologically on disk; the random suffix
    makes collisions between runs started in the same second effectively impossible.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{secrets.token_hex(3)}"


def run_dir(run_id: str, base: Path | None = None) -> Path:
    """Return (and create) the directory that isolates one run's artifacts."""
    target = (base or config.RUNS_DIR) / run_id
    target.mkdir(parents=True, exist_ok=True)
    return target


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def seed_everything(seed: int | None = None) -> int:
    """Seed every RNG this project can reach and return the seed actually used.

    Seeds ``random``, ``numpy``, and — only if already importable — ``torch``. Torch is
    an optional dependency (see ``pyproject.toml``), so it is never imported for its own
    sake here.

    **Determinism is partial, and the limits are documented rather than papered over.**
    Seeding does not make an LLM backend deterministic: remote inference endpoints, batched
    GPU kernels, and any sampling temperature above 0 all introduce run-to-run variation
    that no seed controls. See ``docs/REPRODUCIBILITY.md`` for the full statement.
    """
    seed = config.EVALUATION_CONFIG.random_seed if seed is None else seed

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a core dependency
        logger.warning("numpy not importable; numpy RNG not seeded.")

    if "torch" in sys.modules:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():  # pragma: no cover - needs a GPU
                torch.cuda.manual_seed_all(seed)
        except Exception as exc:  # noqa: BLE001 - never let seeding break a run
            logger.warning("Could not seed torch: %s", exc)

    logger.info("Seeded RNGs with seed=%d (see docs/REPRODUCIBILITY.md for limits).", seed)
    return seed


# --------------------------------------------------------------------------- #
# Environment capture
# --------------------------------------------------------------------------- #
def git_root_matches() -> bool:
    """Prevent Git from borrowing a repository from a directory above the project."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=config.BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return Path(result.stdout.strip()).resolve() == config.BASE_DIR.resolve()
    except (OSError, subprocess.SubprocessError):
        return False


def git_branch() -> str | None:
    if not git_root_matches():
        return None
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=config.BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def source_snapshot_sha256(root: Path) -> str:
    """Hash executable source and build configuration, excluding mutable run inputs."""
    names = {"pyproject.toml", "requirements.txt", "Dockerfile", "Makefile"}
    paths = {path for path in root.glob("*.py") if path.is_file()}
    paths.update(path for path in (root / "scripts").glob("*.py") if path.is_file())
    paths.update(root / name for name in names if (root / name).is_file())
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(f"{fingerprint(path)}  {path.relative_to(root).as_posix()}\n".encode())
    return digest.hexdigest()


def git_commit() -> str | None:
    """Return the current git commit SHA, or None if it cannot be determined."""
    if not git_root_matches():
        return None
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.BASE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


def git_is_dirty() -> bool | None:
    """Return True if the working tree has uncommitted changes, None if undeterminable.

    A run produced from a dirty tree is not reproducible from its commit SHA alone, so
    this flag is recorded in every manifest.
    """
    if not git_root_matches():
        return None
    try:
        out = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain"],
            cwd=config.BASE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return bool(out.stdout.strip())
    except (subprocess.SubprocessError, OSError):
        return None


def package_versions(packages: tuple = _TRACKED_PACKAGES) -> dict[str, str | None]:
    """Map package name -> installed version, or None where the package is absent."""
    import importlib.metadata as md

    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
@dataclass
class RunManifest:
    """Everything needed to trace a set of numbers back to the run that produced them.

    Optional fields default to None and serialize as JSON ``null``. A ``null`` means
    "not recorded", which is a different and more useful claim than a guessed value.
    """

    run_id: str
    timestamp_utc: str

    # Code identity
    git_commit: str | None = None
    git_dirty: bool | None = None

    # Environment
    python_version: str = ""
    platform: str = ""
    package_versions: dict[str, str | None] = field(default_factory=dict)

    # Determinism
    random_seed: int | None = None

    # Generation configuration
    llm_backend: str | None = None
    llm_model: str | None = None
    temperature: float | None = None
    max_new_tokens: int | None = None
    top_p: float | None = None

    # Retrieval configuration
    embedding_model: str | None = None
    retrieval_backend: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    generation_top_k: int | None = None
    evidence_top_k: int | None = None

    # Data
    dataset_name: str | None = None
    dataset_version: str | None = None
    dataset_num_questions: int | None = None
    corpus_id: str | None = None
    corpus_num_documents: int | None = None
    corpus_manifest_sha256: str | None = None

    # Evaluation configuration
    use_llm_judge: bool | None = None
    judge_model: str | None = None

    # Whether the configuration above was read off the live objects or assumed from
    # module defaults. "module defaults" means the run may have used something else.
    config_source: str | None = None

    # Invocation
    command: str | None = None

    # Free-form notes (e.g. "backend unavailable; generation arm not run")
    notes: list[str] = field(default_factory=list)
    git_branch: str | None = None
    source_snapshot_sha256: str | None = None
    details: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "manifest.json"
        atomic_json(target, asdict(self))
        logger.info("Wrote run manifest to %s", target)
        return target


def build_manifest(
    run_id: str,
    *,
    seed: int | None = None,
    model_config: config.ModelConfig | None = None,
    embedding_config: config.EmbeddingConfig | None = None,
    chunking_config: config.ChunkingConfig | None = None,
    retrieval_config: config.RetrievalConfig | None = None,
    dataset_name: str | None = None,
    dataset_version: str | None = None,
    dataset_num_questions: int | None = None,
    corpus_id: str | None = None,
    corpus_num_documents: int | None = None,
    corpus_manifest_sha256: str | None = None,
    use_llm_judge: bool | None = None,
    judge_model: str | None = None,
    evidence_top_k: int | None = None,
    command: str | None = None,
    notes: list[str] | None = None,
) -> RunManifest:
    """Assemble a manifest from the configuration actually in use, plus run parameters.

    **Pass the live configuration objects.** ``BaselineLLM`` and ``RAGPipeline`` both
    accept per-instance config overrides, so the module-level singletons in ``config`` are
    not necessarily what a run used. When these arguments are omitted the function falls
    back to those singletons and records ``config_source: "module defaults"``, so a reader
    can tell whether the configuration was observed or assumed. A manifest that
    confidently states the wrong model is worse than one that flags the uncertainty.

    Callers in this repository pass the configs recorded on
    ``harness.ExperimentOutcome``, which are read off the live instances.

    Only the environment and the supplied configuration are read here; nothing is
    inferred. Arguments the caller does not supply stay None.
    """
    observed = any(
        c is not None for c in (model_config, embedding_config, chunking_config, retrieval_config)
    )
    model_cfg = model_config or config.MODEL_CONFIG
    embed_cfg = embedding_config or config.EMBEDDING_CONFIG
    chunk_cfg = chunking_config or config.CHUNKING_CONFIG
    retrieval_cfg = retrieval_config or config.RETRIEVAL_CONFIG
    llm_model = model_cfg.ollama_model_name if model_cfg.backend == "ollama" else model_cfg.model_id

    return RunManifest(
        run_id=run_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=git_commit(),
        git_dirty=git_is_dirty(),
        git_branch=git_branch(),
        source_snapshot_sha256=source_snapshot_sha256(config.BASE_DIR),
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        package_versions=package_versions(),
        random_seed=seed,
        llm_backend=model_cfg.backend,
        llm_model=llm_model,
        temperature=model_cfg.temperature,
        max_new_tokens=model_cfg.max_new_tokens,
        top_p=model_cfg.top_p,
        embedding_model=embed_cfg.model_name,
        retrieval_backend="faiss",
        chunk_size=chunk_cfg.chunk_size,
        chunk_overlap=chunk_cfg.chunk_overlap,
        generation_top_k=retrieval_cfg.top_k,
        evidence_top_k=(
            evidence_top_k if evidence_top_k is not None else retrieval_cfg.evidence_top_k
        ),
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_num_questions=dataset_num_questions,
        corpus_id=corpus_id,
        corpus_num_documents=corpus_num_documents,
        corpus_manifest_sha256=corpus_manifest_sha256,
        use_llm_judge=use_llm_judge,
        judge_model=judge_model,
        config_source=("observed from live objects" if observed else "module defaults"),
        command=command if command is not None else " ".join(sys.argv) or None,
        notes=list(notes or []),
    )


def load_manifest(directory: Path) -> dict[str, Any]:
    """Read a manifest.json back from a run directory."""
    target = Path(directory) / "manifest.json"
    if not target.exists():
        raise FileNotFoundError(f"No manifest.json in {directory}")
    return json.loads(target.read_text(encoding="utf-8"))
