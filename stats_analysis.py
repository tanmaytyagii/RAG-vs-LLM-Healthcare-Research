"""
stats_analysis.py
=================
Paired statistical analysis of the LLM arm against the RAG arm.

Why the module is not called ``statistics.py``
----------------------------------------------
The audit brief suggested ``statistics.py``. That name shadows the Python standard
library's ``statistics`` module for every import in the project, because the repository
root is on ``sys.path``. The breakage would be silent and intermittent — third-party code
that does ``import statistics`` would receive this module instead. ``stats_analysis.py``
is used instead; nothing else about the requested design changed.

Design
------
Both arms answer the **same** questions, so every comparison here is **paired**: the unit
of analysis is the per-question difference, which removes between-question variance (some
questions are simply harder) and is substantially more powerful than an unpaired test at
these sample sizes.

Three things are reported for every metric, because no one of them is sufficient:

- a **paired bootstrap CI**, which gives the plausible range of the difference;
- a **Wilcoxon signed-rank test**, which gives a p-value without assuming normality;
- an **effect size**, which gives the magnitude — a p-value alone says nothing about it.

The module is deliberately conservative about what it will claim. It refuses to run a
test on fewer than :data:`MIN_PAIRS_FOR_TEST` pairs, and it attaches an explicit
underpowered warning to any result computed from fewer than
:data:`ADEQUATELY_POWERED_PAIRS` pairs. With the 10-question starter dataset in this
repository, **every** result is flagged underpowered, which is the honest description.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from logging_utils import get_logger

logger = get_logger(__name__)

#: Below this many valid pairs, no test is run at all — a p-value from 4 pairs is noise.
MIN_PAIRS_FOR_TEST = 6

#: Below this many valid pairs, results carry an explicit underpowered warning.
#: Wilcoxon cannot produce p < 0.05 two-sided with fewer than 6 non-zero pairs, and
#: ~20 pairs is a conventional floor for a moderate effect at 80% power.
ADEQUATELY_POWERED_PAIRS = 20

#: Bootstrap resamples. 10,000 gives a stable 95% CI to about the third decimal.
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000


@dataclass
class PairedComparison:
    """The complete statistical result for one metric. Unmeasurable fields stay None."""

    metric: str
    n_questions_total: int
    n_valid_pairs: int
    n_dropped_incomplete: int

    llm_mean: float | None = None
    rag_mean: float | None = None
    mean_difference: float | None = None
    median_difference: float | None = None

    ci_lower: float | None = None
    ci_upper: float | None = None
    ci_level: float = 0.95
    bootstrap_resamples: int | None = None
    bootstrap_seed: int | None = None

    wilcoxon_statistic: float | None = None
    wilcoxon_p_value: float | None = None
    n_zero_differences: int | None = None

    cohens_dz: float | None = None
    rank_biserial_r: float | None = None

    underpowered: bool | None = None
    analysis_status: str = "exploratory"
    mcnemar_p_value: float | None = None
    holm_p_value: float | None = None
    discordant_pairs: int | None = None
    missingness_bounds: tuple[float, float] | None = None
    test_performed: bool = False
    #: True when the sample is too small for any inferential test, so the effect size
    #: above is a description of these particular pairs and nothing more. The value is
    #: still mathematically correct — d_z at n=2 is a real number — but it carries no
    #: information about a population, and a large magnitude there is not evidence.
    effect_size_descriptive_only: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def direction(self) -> str | None:
        """'RAG higher', 'LLM higher', or 'no difference'. None if not computed."""
        if self.mean_difference is None:
            return None
        if self.mean_difference > 0:
            return "RAG higher"
        if self.mean_difference < 0:
            return "LLM higher"
        return "no difference"


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def build_pairs(
    df: pd.DataFrame, metric: str, *, question_ids: Sequence[str] | None = None
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Extract per-question (LLM, RAG) value pairs for one metric.

    A question contributes a pair only when **both** arms have a non-missing value for
    that metric. Questions where either arm is missing are dropped and counted, never
    imputed: filling a missing score with a mean or a zero would fabricate an observation,
    which is the class of problem this audit exists to remove.

    Returns:
        ``(llm_values, rag_values, question_ids, n_dropped)``, aligned by index.
    """
    required = {"question_id", "system", metric}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"DataFrame is missing required column(s): {sorted(missing)}")

    # Refuse to pair a frame with more than one row per (question_id, system). The
    # pivot below would silently keep one value and discard the rest, quietly changing
    # the numbers. This is not hypothetical: `evaluation.consolidate_runs()` stacks
    # several runs, and the same question_id then appears once per run. Combining runs
    # is a legitimate thing to want, but it needs an explicit decision about how to
    # pool them, not an accidental "first row wins".
    duplicated = df.duplicated(subset=["question_id", "system"], keep=False)
    if duplicated.any():
        offenders = (
            df.loc[duplicated, ["question_id", "system"]]
            .drop_duplicates()
            .head(5)
            .to_dict("records")
        )
        n_runs = df["run_id"].nunique() if "run_id" in df.columns else None
        hint = (
            f" The frame spans {n_runs} run(s); analyse one run at a time, or pool "
            "replicates explicitly before calling this."
            if n_runs and n_runs > 1
            else ""
        )
        raise ValueError(
            f"Multiple rows found for the same (question_id, system) on metric "
            f"{metric!r}; pairing would silently discard data. Examples: {offenders}.{hint}"
        )

    if "run_id" in df and (df["run_id"].nunique(dropna=False) > 1 or df["run_id"].isna().any()):
        raise ValueError("Pairing requires exactly one run; cross-run pairing is prohibited.")
    if df["question_id"].isna().any() or not df["system"].isin(("LLM", "RAG")).all():
        raise ValueError("Pairing requires question IDs and recognized arm labels.")
    numeric = pd.to_numeric(df[metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
    wide = df.assign(**{metric: numeric}).pivot(
        index="question_id", columns="system", values=metric
    )
    names = list(dict.fromkeys([*wide.index, *(question_ids or [])]))
    wide = wide.reindex(index=names, columns=["LLM", "RAG"])
    n_questions = len(wide)
    complete = wide.dropna(subset=["LLM", "RAG"])
    return (
        complete["LLM"].to_numpy(dtype=float),
        complete["RAG"].to_numpy(dtype=float),
        list(complete.index.astype(str)),
        n_questions - len(complete),
    )


# --------------------------------------------------------------------------- #
# A. Paired bootstrap confidence interval
# --------------------------------------------------------------------------- #
def paired_bootstrap_ci(
    llm_values: Sequence[float],
    rag_values: Sequence[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int | None = None,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI for the mean paired difference (RAG − LLM).

    Resampling is over **pairs**, not over the two arms independently, which is what
    preserves the pairing. Uses a seeded ``numpy.random.Generator`` so the interval is
    reproducible; the seed is recorded in the result and in the run manifest.

    Returns ``(None, None)`` when there are too few pairs to resample meaningfully.
    """
    llm = np.asarray(llm_values, dtype=float)
    rag = np.asarray(rag_values, dtype=float)
    if llm.size != rag.size:
        raise ValueError("Paired arrays must have equal length")
    if llm.size < 2:
        return None, None

    seed = config.EVALUATION_CONFIG.random_seed if seed is None else seed
    rng = np.random.default_rng(seed)
    differences = rag - llm
    n = differences.size

    indices = rng.integers(0, n, size=(resamples, n))
    means = differences[indices].mean(axis=1)

    alpha = 1.0 - ci_level
    lower = float(np.percentile(means, 100 * alpha / 2))
    upper = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return round(lower, 4), round(upper, 4)


# --------------------------------------------------------------------------- #
# B. Wilcoxon signed-rank test
# --------------------------------------------------------------------------- #
def wilcoxon_signed_rank(
    llm_values: Sequence[float], rag_values: Sequence[float]
) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired differences.

    Ties (zero differences) are handled with ``zero_method="wilcox"``, which discards them
    and reduces the effective sample size accordingly — the count of discarded pairs is
    returned so a reader can see how much data the test actually used. If every difference
    is zero, no test is possible and the result says so rather than returning a p-value.

    Returns a dict with ``statistic``, ``p_value``, ``n_zero_differences``, and ``notes``.
    """
    llm = np.asarray(llm_values, dtype=float)
    rag = np.asarray(rag_values, dtype=float)
    differences = rag - llm
    n_zero = int(np.sum(differences == 0))
    n_nonzero = int(differences.size - n_zero)
    notes: list[str] = []

    if differences.size == 0:
        return {
            "statistic": None,
            "p_value": None,
            "n_zero_differences": 0,
            "notes": ["No valid pairs; no test performed."],
        }
    if n_nonzero == 0:
        return {
            "statistic": None,
            "p_value": None,
            "n_zero_differences": n_zero,
            "notes": ["All paired differences were exactly zero; no test performed."],
        }
    if n_nonzero < MIN_PAIRS_FOR_TEST:
        return {
            "statistic": None,
            "p_value": None,
            "n_zero_differences": n_zero,
            "notes": [
                f"Only {n_nonzero} non-zero pair(s); below the minimum of "
                f"{MIN_PAIRS_FOR_TEST}. No test performed — a two-sided Wilcoxon test "
                "cannot reach p < 0.05 at this sample size regardless of the data."
            ],
        }

    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return {
            "statistic": None,
            "p_value": None,
            "n_zero_differences": n_zero,
            "notes": ["scipy is not installed; Wilcoxon test skipped."],
        }

    result = wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
    if n_zero:
        notes.append(f"{n_zero} zero-difference pair(s) discarded by zero_method='wilcox'.")
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n_zero_differences": n_zero,
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# C. Effect size
# --------------------------------------------------------------------------- #
#: Standard deviations at or below this are treated as degenerate. Exact float equality
#: is not enough: differences that are mathematically identical can still differ in the
#: last bits, leaving an sd around 1e-17 that inflates d_z to ~1e16.
_DEGENERATE_SD = 1e-12


def cohens_dz(llm_values: Sequence[float], rag_values: Sequence[float]) -> float | None:
    """Cohen's *d_z* for paired samples: mean(difference) / sd(difference).

    Defined on the **differences**, not on the raw arms, which is what the subscript *z*
    denotes. It is not comparable to a between-groups Cohen's *d* and should not be
    interpreted with the usual 0.2/0.5/0.8 between-groups landmarks without noting that
    it depends on the within-pair correlation.

    Returns ``None`` for fewer than 2 pairs, or when the differences are constant. A
    constant non-zero difference has an undefined (infinite) *d_z*, not an enormous one:
    reporting ``4.9e15`` would be a floating-point artifact presented as an effect size.
    The comparison's ``notes`` record why it was omitted.
    """
    llm = np.asarray(llm_values, dtype=float)
    rag = np.asarray(rag_values, dtype=float)
    if llm.size < 2:
        return None
    differences = rag - llm
    sd = float(np.std(differences, ddof=1))
    if not math.isfinite(sd) or sd <= _DEGENERATE_SD:
        return None
    value = float(np.mean(differences)) / sd
    if not math.isfinite(value):
        return None
    return round(value, 4)


def rank_biserial_correlation(
    llm_values: Sequence[float], rag_values: Sequence[float]
) -> float | None:
    """Matched-pairs rank-biserial correlation, the effect size paired with Wilcoxon.

    Computed as ``(sum of positive ranks − sum of negative ranks) / sum of all ranks`` over
    the non-zero differences, giving a value in ``[-1, 1]``: +1 means RAG scored higher on
    every question, −1 means the LLM did. Unlike *d_z* it is distribution-free, which makes
    it the more defensible companion to a non-parametric test.
    """
    llm = np.asarray(llm_values, dtype=float)
    rag = np.asarray(rag_values, dtype=float)
    differences = rag - llm
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return None

    from scipy.stats import rankdata

    ranks = rankdata(np.abs(nonzero))
    positive = float(np.sum(ranks[nonzero > 0]))
    negative = float(np.sum(ranks[nonzero < 0]))
    total = positive + negative
    if total == 0:
        return None
    return round((positive - negative) / total, 4)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def compare_metric(
    df: pd.DataFrame,
    metric: str,
    *,
    seed: int | None = None,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    question_ids: Sequence[str] | None = None,
    method: str = "wilcoxon",
) -> PairedComparison:
    """Run the full paired analysis for one metric and return a populated result."""
    seed = config.EVALUATION_CONFIG.random_seed if seed is None else seed
    llm, rag, _question_ids, n_dropped = build_pairs(df, metric, question_ids=question_ids)
    n_pairs = int(llm.size)
    n_total = n_pairs + n_dropped

    result = PairedComparison(
        metric=metric,
        n_questions_total=n_total,
        n_valid_pairs=n_pairs,
        n_dropped_incomplete=n_dropped,
        ci_level=ci_level,
        underpowered=True if n_pairs < ADEQUATELY_POWERED_PAIRS else None,
    )

    if n_dropped:
        result.notes.append(
            f"{n_dropped} question(s) dropped: the metric was missing for at least one "
            "arm. Missing values were not imputed."
        )

    if method == "mcnemar" and n_total:
        result.missingness_bounds = binary_missingness_bounds(rag - llm, n_dropped)

    if n_pairs == 0:
        result.notes.append(
            f"No question had a value of '{metric}' for both arms. Nothing was computed."
        )
        return result

    result.llm_mean = round(float(np.mean(llm)), 4)
    result.rag_mean = round(float(np.mean(rag)), 4)
    differences = rag - llm
    result.mean_difference = round(float(np.mean(differences)), 4)
    result.median_difference = round(float(np.median(differences)), 4)

    lower, upper = paired_bootstrap_ci(llm, rag, resamples=resamples, ci_level=ci_level, seed=seed)
    result.ci_lower, result.ci_upper = lower, upper
    if lower is not None:
        result.bootstrap_resamples = resamples
        result.bootstrap_seed = seed

    if method == "mcnemar":
        from scipy.stats import binomtest

        if not np.isin(llm, (0, 1)).all() or not np.isin(rag, (0, 1)).all():
            raise ValueError("Exact McNemar requires paired binary outcomes")
        wins = int(np.sum(differences == 1))
        losses = int(np.sum(differences == -1))
        result.discordant_pairs = wins + losses
        if result.discordant_pairs:
            result.mcnemar_p_value = float(binomtest(wins, wins + losses, 0.5).pvalue)
            result.test_performed = True
        else:
            result.notes.append("No discordant pairs; exact McNemar was omitted.")
    elif method == "wilcoxon":
        wilcoxon_result = wilcoxon_signed_rank(llm, rag)
        result.wilcoxon_statistic = wilcoxon_result["statistic"]
        result.wilcoxon_p_value = wilcoxon_result["p_value"]
        result.n_zero_differences = wilcoxon_result["n_zero_differences"]
        result.notes.extend(wilcoxon_result["notes"])
        result.test_performed = wilcoxon_result["p_value"] is not None
        result.cohens_dz = cohens_dz(llm, rag)
        result.rank_biserial_r = rank_biserial_correlation(llm, rag)
    elif method != "descriptive":
        raise ValueError(f"Unknown statistical method {method!r}")

    result.effect_size_descriptive_only = not result.test_performed and n_pairs > 0
    if result.effect_size_descriptive_only and (
        result.cohens_dz is not None or result.rank_biserial_r is not None
    ):
        result.notes.append(
            f"Effect size is DESCRIPTIVE ONLY: no inferential test could be run at "
            f"n={n_pairs}, so the magnitude below summarises these {n_pairs} pair(s) and "
            "supports no claim about a population. Large values are expected at tiny n "
            "and are not evidence of a large effect."
        )

    if method == "wilcoxon" and result.cohens_dz is None and n_pairs >= 2:
        result.notes.append(
            "Cohen's d_z omitted: the paired differences are constant, so the "
            "standardized effect size is undefined. The rank-biserial correlation is "
            "still reported and is the more robust measure here."
        )

    if result.underpowered:
        result.notes.append(
            "UNDERPOWERED flag retained for compatibility with historical reports. "
            "Power is unassessed without an outcome-specific design."
        )
    return result


def compare_all_metrics(
    df: pd.DataFrame,
    metrics: Sequence[str] | None = None,
    *,
    seed: int | None = None,
    question_ids: Sequence[str] | None = None,
    primary_metric: str | None = None,
    secondary_family: Sequence[str] = (),
) -> list[PairedComparison]:
    """Run :func:`compare_metric` across every metric present in the frame."""
    if metrics is None:
        from evaluation import METRIC_COLUMNS

        metrics = [m for m in METRIC_COLUMNS if m in df.columns]
    results = []
    for metric in metrics:
        try:
            method = "descriptive"
            if metric == primary_metric == "native_correctness":
                method = "mcnemar"
            elif metric in secondary_family:
                method = "wilcoxon"
            results.append(
                compare_metric(df, metric, seed=seed, question_ids=question_ids, method=method)
            )
        except KeyError as exc:
            logger.warning("Skipping metric %s: %s", metric, exc)
    tested = sorted(
        (result for result in results if result.wilcoxon_p_value is not None),
        key=lambda result: result.wilcoxon_p_value,
    )
    adjusted = 0.0
    for index, result in enumerate(tested):
        adjusted = max(
            adjusted, min(1.0, (len(secondary_family) - index) * result.wilcoxon_p_value)
        )
        result.holm_p_value = adjusted
    return results


def write_statistics_json(comparisons: Sequence[PairedComparison], run_id: str) -> Path:
    """Persist the statistical results to ``results/runs/<run_id>/statistics.json``."""
    paths = config.run_paths(run_id)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    target = paths["statistics_json"]
    payload = {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "min_pairs_for_test": MIN_PAIRS_FOR_TEST,
        "comparisons": [asdict(c) for c in comparisons],
        "interpretation_note": (
            "Pairing is within a single run. An unavailable test has a null p-value. "
            "Power is unassessed. effect_size_descriptive_only marks a descriptive estimate."
        ),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote statistical analysis to %s", target)
    return target


def format_statistics_markdown(comparisons: Sequence[PairedComparison]) -> str:
    """Render the comparisons as a Markdown section for the run report."""
    lines = [
        "## Paired statistical analysis",
        "",
        "Every row is paired by `question_id`. `n` counts questions where **both** arms "
        "produced a value; questions missing either arm were dropped, not imputed.",
        "",
        "| Metric | n | Mean diff (RAG−LLM) | 95% CI | p-value | Holm p | Cohen's d_z | Rank-biserial r | Analysis |",
        "|---|:--:|---|---|---|---|---|---|---|",
    ]
    for c in comparisons:
        if c.n_valid_pairs == 0:
            lines.append(f"| `{c.metric}` | 0 | — | — | — | — | — | — | unavailable |")
            continue
        ci = "—" if c.ci_lower is None else f"[{c.ci_lower:+.3f}, {c.ci_upper:+.3f}]"
        p_value = c.mcnemar_p_value if c.mcnemar_p_value is not None else c.wilcoxon_p_value
        p = "not run" if p_value is None else f"{p_value:.4f}"
        holm = "—" if c.holm_p_value is None else f"{c.holm_p_value:.4f}"
        # A dagger marks an effect size computed where no test could run, so the two
        # columns cannot be read independently of each other.
        mark = " †" if c.effect_size_descriptive_only else ""
        dz = "—" if c.cohens_dz is None else f"{c.cohens_dz:+.3f}{mark}"
        rb = "—" if c.rank_biserial_r is None else f"{c.rank_biserial_r:+.3f}{mark}"
        analysis = (
            "McNemar"
            if c.mcnemar_p_value is not None
            else "Wilcoxon"
            if c.test_performed
            else "descriptive"
        )
        lines.append(
            f"| `{c.metric}` | {c.n_valid_pairs} | {c.mean_difference:+.3f} | {ci} | "
            f"{p} | {holm} | {dz} | {rb} | {analysis} |"
        )
    if any(c.effect_size_descriptive_only for c in comparisons):
        lines += [
            "",
            "† **Descriptive only.** No inferential test could be run at this sample size "
            f"(fewer than {MIN_PAIRS_FOR_TEST} non-zero pairs), so the effect size "
            "summarises the observed pairs and supports no claim about a population. A "
            "large magnitude beside `not run` is expected at tiny n and is not evidence "
            "of a large effect.",
        ]
    lines += [
        "",
        "Intervals describe complete pairs and rely on representative, independent sampling units.",
        "Power is unassessed. A p-value does not supply a sample-size justification.",
        "",
    ]
    return "\n".join(lines)


def paired_binary_power(
    n: int, *, difference: float, disagreement: float, alpha: float = 0.05
) -> float:
    """Unconditional power of the exact two-sided McNemar test for iid pairs.

    The count of discordant pairs is binomial with probability disagreement.
    Conditional on discordance, the probability of a RAG-only success is
    (disagreement + difference) / (2 * disagreement).
    """
    from scipy.stats import binom

    if not (1 <= n <= 100_000 and 0 < alpha < 1 and 0 < abs(difference) <= disagreement <= 1):
        raise ValueError(
            "Require a nonzero difference, feasible disagreement and valid n and alpha"
        )
    conditional = (disagreement + abs(difference)) / (2 * disagreement)
    discordances = np.arange(1, n + 1)
    cutoffs = binom.ppf(alpha / 2, discordances, 0.5)
    cutoffs -= binom.cdf(cutoffs, discordances, 0.5) > alpha / 2
    rejection = binom.cdf(cutoffs, discordances, conditional) + binom.sf(
        discordances - cutoffs - 1, discordances, conditional
    )
    return float(np.dot(binom.pmf(discordances, n, disagreement), rejection))


def binary_missingness_bounds(differences: Sequence[float], n_missing: int) -> tuple[float, float]:
    """Best and worst paired binary differences when missing slots could range from -1 to +1."""
    values = np.asarray(differences, dtype=float)
    if n_missing < 0 or not np.isin(values, (-1, 0, 1)).all() or not len(values) + n_missing:
        raise ValueError("Require observed binary differences or a positive missing count")
    total = len(values) + n_missing
    return (float((values.sum() - n_missing) / total), float((values.sum() + n_missing) / total))
