#!/usr/bin/env python3
"""
scripts/check_integrity.py
==========================
Source-level tripwires against reintroducing the defects the pre-publication audit
removed. Run by CI and by ``tests/test_integrity_check.py``.

    python scripts/check_integrity.py

**These checks are defence in depth, not the primary guard.** The behavioural tests in
``tests/`` are what actually prove the properties hold — they catch all 17 defects tried
under mutation testing. This script exists because a source-level check fails faster and
names the specific mistake, which a failing assertion deep in a test does less clearly.

Why AST rather than grep. The earlier CI step was ``grep -E 'else 0\\.(72|88|27|09)'``,
which a one-character edit defeats: ``else 0.720`` is the same number and does not match.
Parsing the source means the check sees the *value* ``0.72`` however it was spelled —
``0.720``, ``7.2e-1``, ``.72`` — and it ignores the string ``"0.72"`` inside a docstring,
which a grep cannot distinguish from code.

Deliberately not a general static analyzer. It answers four narrow questions about two
files and stops there.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent

#: Values from the paper's Tables II-III. These were the hardcoded fallbacks.
#: Comparison is on the parsed float, so spelling does not matter.
FORBIDDEN_VALUES = {0.72, 0.88, 0.27, 0.09}

#: Files that compute or orchestrate metrics. Tests and docs are exempt by design:
#: the regression tests must be able to name the forbidden values.
GUARDED_FILES = ("evaluation.py", "harness.py", "stats_analysis.py")

#: Functions whose return value is a metric. They may return None or a computed
#: expression, never a bare numeric literal.
SCORER_SUFFIXES = ("_proxy", "_ratio", "_diversity")


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


def _iter_nodes(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    yield from ast.walk(tree)


def check_forbidden_literals(path: Path) -> list[Finding]:
    """No paper-headline value may appear as a numeric constant in guarded code."""
    findings = []
    for node in _iter_nodes(path):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            if node.value in FORBIDDEN_VALUES:
                findings.append(
                    Finding(
                        path.name,
                        node.lineno,
                        "forbidden-literal",
                        f"numeric literal {node.value} is a value from the paper's "
                        "Tables II-III and must not appear in metric code",
                    )
                )
    return findings


def check_no_label_branching(path: Path) -> list[Finding]:
    """``score_answer`` must not change what it computes based on the arm label."""
    findings = []
    for node in _iter_nodes(path):
        if not (isinstance(node, ast.FunctionDef) and node.name == "score_answer"):
            continue
        for inner in ast.walk(node):
            # The one legitimate use is validating the argument, which compares against
            # the literal tuple ("LLM", "RAG") and raises. Any other comparison on
            # `system` would let the metric depend on which arm produced the answer.
            if isinstance(inner, ast.Compare) and isinstance(inner.left, ast.Name):
                if inner.left.id != "system":
                    continue
                is_membership = any(isinstance(op, (ast.In, ast.NotIn)) for op in inner.ops)
                if not is_membership:
                    findings.append(
                        Finding(
                            path.name,
                            inner.lineno,
                            "label-branching",
                            "score_answer compares `system` outside the argument "
                            "validation; scoring must not depend on the arm label",
                        )
                    )
    return findings


def check_scorers_return_no_literals(path: Path) -> list[Finding]:
    """A scorer returns a measurement or None, never a hardcoded number."""
    findings = []
    for node in _iter_nodes(path):
        if not isinstance(node, ast.FunctionDef):
            continue
        if not node.name.endswith(SCORER_SUFFIXES):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Constant):
                if isinstance(inner.value.value, (int, float)) and not isinstance(
                    inner.value.value, bool
                ):
                    findings.append(
                        Finding(
                            path.name,
                            inner.lineno,
                            "literal-return",
                            f"{node.name} returns the literal {inner.value.value}; a "
                            "metric without its input must return None, not a number",
                        )
                    )
    return findings


def check_no_private_api_use(path: Path) -> list[Finding]:
    """Callers must use the public ``generate()``, not ``BaselineLLM._dispatch``."""
    findings = []
    for node in _iter_nodes(path):
        if isinstance(node, ast.Attribute) and node.attr == "_dispatch":
            findings.append(
                Finding(
                    path.name,
                    node.lineno,
                    "private-api",
                    "reaches into BaselineLLM._dispatch; use the public generate()",
                )
            )
    return findings


def run_checks(repo: Path = REPO) -> list[Finding]:
    """Run every check over the guarded files plus the private-API check elsewhere."""
    findings: list[Finding] = []
    for name in GUARDED_FILES:
        path = repo / name
        if not path.exists():
            continue
        findings += check_forbidden_literals(path)
        findings += check_no_label_branching(path)
        findings += check_scorers_return_no_literals(path)

    for name in ("rag_pipeline.py", "evaluation.py", "harness.py", "app.py"):
        path = repo / name
        if path.exists():
            findings += check_no_private_api_use(path)
    return findings


def main() -> int:
    findings = run_checks()
    if not findings:
        print("Research-integrity checks passed:")
        print(f"  - no paper-headline literals in {', '.join(GUARDED_FILES)}")
        print("  - score_answer does not branch on the arm label")
        print("  - scorers return measurements or None, never a literal")
        print("  - no module reaches into BaselineLLM._dispatch")
        return 0

    print(f"Research-integrity checks FAILED ({len(findings)} finding(s)):\n", file=sys.stderr)
    for f in findings:
        print(f"  {f.file}:{f.line}  [{f.rule}]  {f.message}", file=sys.stderr)
    print(
        "\nThese guard the defects removed in the pre-publication audit; see "
        "docs/REPOSITORY_AUDIT.md.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
