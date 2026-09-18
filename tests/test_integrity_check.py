"""Tests for the AST integrity tripwires in scripts/check_integrity.py.

These verify the *checker*, not the repository: that it passes on the real tree, and
that it actually fires on each defect it claims to guard — including spellings a
regular-expression tripwire cannot catch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from check_integrity import (  # noqa: E402
    FORBIDDEN_VALUES,
    check_forbidden_literals,
    check_no_label_branching,
    check_no_private_api_use,
    check_scorers_return_no_literals,
    run_checks,
)


def write(tmp_path: Path, name: str, source: str) -> Path:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return path


class TestPassesOnThisRepository:
    def test_clean_tree_has_no_findings(self):
        findings = run_checks(REPO)
        assert findings == [], f"integrity findings in the working tree: {findings}"


class TestForbiddenLiterals:
    @pytest.mark.parametrize("spelling", ["0.72", "0.720", "7.2e-1", ".72"])
    def test_catches_every_spelling_of_the_same_value(self, tmp_path, spelling):
        """The point of parsing rather than grepping: the value, not the text."""
        path = write(tmp_path, "evaluation.py", f"def f():\n    return {spelling}\n")
        assert check_forbidden_literals(path), f"missed spelling {spelling}"

    @pytest.mark.parametrize("value", sorted(FORBIDDEN_VALUES))
    def test_catches_each_paper_headline_value(self, tmp_path, value):
        path = write(tmp_path, "evaluation.py", f"x = {value}\n")
        assert check_forbidden_literals(path)

    def test_ignores_the_value_inside_a_docstring(self, tmp_path):
        """Docs must be free to discuss 0.72; a grep cannot make this distinction."""
        path = write(
            tmp_path,
            "evaluation.py",
            '"""The old code defaulted to 0.72 for the LLM arm."""\n\ndef f():\n    return None\n',
        )
        assert check_forbidden_literals(path) == []

    def test_ignores_the_value_inside_a_comment(self, tmp_path):
        path = write(tmp_path, "evaluation.py", "# once defaulted to 0.88\nx = 1\n")
        assert check_forbidden_literals(path) == []

    def test_allows_unrelated_constants(self, tmp_path):
        path = write(tmp_path, "evaluation.py", "score = 0.9 if flag else 0.75\n")
        assert check_forbidden_literals(path) == []


class TestLabelBranching:
    def test_catches_equality_branch_on_system(self, tmp_path):
        path = write(
            tmp_path,
            "evaluation.py",
            "def score_answer(system):\n"
            "    if system == 'LLM':\n        return None\n    return 1\n",
        )
        assert check_no_label_branching(path)

    def test_catches_inequality_branch_on_system(self, tmp_path):
        path = write(
            tmp_path,
            "evaluation.py",
            "def score_answer(system):\n    x = 0 if system != 'RAG' else 1\n    return x\n",
        )
        assert check_no_label_branching(path)

    def test_allows_the_argument_validation_membership_test(self, tmp_path):
        """`system not in ("LLM", "RAG")` is the one legitimate comparison."""
        path = write(
            tmp_path,
            "evaluation.py",
            "def score_answer(system):\n"
            "    if system not in ('LLM', 'RAG'):\n        raise ValueError(system)\n",
        )
        assert check_no_label_branching(path) == []

    def test_ignores_label_comparisons_outside_score_answer(self, tmp_path):
        path = write(
            tmp_path,
            "evaluation.py",
            "def render(system):\n    return 'a' if system == 'LLM' else 'b'\n",
        )
        assert check_no_label_branching(path) == []


class TestScorerReturns:
    def test_catches_a_scorer_returning_a_literal(self, tmp_path):
        path = write(tmp_path, "evaluation.py", "def some_proxy(x):\n    return 0.5\n")
        assert check_scorers_return_no_literals(path)

    def test_allows_returning_none(self, tmp_path):
        path = write(tmp_path, "evaluation.py", "def some_proxy(x):\n    return None\n")
        assert check_scorers_return_no_literals(path) == []

    def test_allows_returning_a_computed_value(self, tmp_path):
        path = write(tmp_path, "evaluation.py", "def some_proxy(x):\n    return round(x / 2, 4)\n")
        assert check_scorers_return_no_literals(path) == []

    def test_ignores_non_scorer_functions(self, tmp_path):
        path = write(tmp_path, "evaluation.py", "def helper(x):\n    return 0.5\n")
        assert check_scorers_return_no_literals(path) == []


class TestPrivateApi:
    def test_catches_dispatch_use(self, tmp_path):
        path = write(tmp_path, "rag_pipeline.py", "def f(gen):\n    return gen._dispatch(1, 2)\n")
        assert check_no_private_api_use(path)

    def test_allows_public_generate(self, tmp_path):
        path = write(tmp_path, "rag_pipeline.py", "def f(gen):\n    return gen.generate(1, 2)\n")
        assert check_no_private_api_use(path) == []
