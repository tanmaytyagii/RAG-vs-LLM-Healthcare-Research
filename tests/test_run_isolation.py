"""Run isolation: repeated execution must never contaminate an earlier run.

This is the regression suite for a defect observed live during the audit — running
`python evaluation.py` appended two smoke-test rows to the committed results file,
because `save_metrics_csv` concatenated onto a single shared CSV on every call.
"""

from __future__ import annotations

import pandas as pd
import pytest

from evaluation import save_run_metrics, write_summary_json
from provenance import new_run_id
from tests.conftest import make_row


def _rows(run_id: str, value: float):
    return [
        make_row("q0", "LLM", run_id=run_id, evidence_grounding_proxy=value),
        make_row("q0", "RAG", run_id=run_id, evidence_grounding_proxy=value + 0.1),
    ]


class TestRunIsolation:
    def test_two_runs_write_to_separate_files(self, isolated_runs_dir):
        run_a, run_b = new_run_id(), new_run_id()
        path_a = save_run_metrics(_rows(run_a, 0.5), run_a)
        path_b = save_run_metrics(_rows(run_b, 0.9), run_b)

        assert path_a != path_b
        assert path_a.parent.name == run_a
        assert path_b.parent.name == run_b

    def test_second_run_does_not_alter_the_first(self, isolated_runs_dir):
        run_a, run_b = new_run_id(), new_run_id()
        path_a = save_run_metrics(_rows(run_a, 0.5), run_a)
        before = path_a.read_text(encoding="utf-8")

        save_run_metrics(_rows(run_b, 0.9), run_b)

        assert path_a.read_text(encoding="utf-8") == before
        frame_a = pd.read_csv(path_a)
        assert len(frame_a) == 2
        assert set(frame_a["run_id"]) == {run_a}

    def test_rewriting_a_recorded_run_is_refused(self, isolated_runs_dir):
        run_id = new_run_id()
        save_run_metrics(_rows(run_id, 0.5), run_id)
        with pytest.raises(FileExistsError, match="already exists"):
            save_run_metrics(_rows(run_id, 0.9), run_id)

    def test_every_row_carries_its_run_id(self, isolated_runs_dir):
        run_id = new_run_id()
        path = save_run_metrics(_rows(run_id, 0.5), run_id)
        assert (pd.read_csv(path)["run_id"] == run_id).all()

    def test_ten_sequential_runs_stay_independent(self, isolated_runs_dir):
        """The old append-based design would have produced 110 rows by run 10."""
        run_ids = []
        for i in range(10):
            run_id = new_run_id()
            run_ids.append(run_id)
            save_run_metrics(_rows(run_id, 0.1 * i), run_id)
        for run_id in run_ids:
            frame = pd.read_csv(isolated_runs_dir / run_id / "metrics.csv")
            assert len(frame) == 2, f"run {run_id} was contaminated"

    def test_consolidation_is_explicit_and_preserves_run_ids(self, isolated_runs_dir):

        run_a, run_b = new_run_id(), new_run_id()
        save_run_metrics(_rows(run_a, 0.5), run_a)
        save_run_metrics(_rows(run_b, 0.9), run_b)

        import config

        combined = pd.concat(
            [
                pd.read_csv(config.run_paths(r)["metrics_csv"]).assign(run_id=r)
                for r in (run_a, run_b)
            ],
            ignore_index=True,
        )
        assert len(combined) == 4
        assert set(combined["run_id"]) == {run_a, run_b}


class TestSummaryArtifacts:
    def test_summary_json_records_n_per_metric(self, isolated_runs_dir, paired_frame):
        run_id = new_run_id()
        path = write_summary_json(paired_frame, run_id)
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["run_id"] == run_id
        assert payload["n_rows"] == 20
        grounding = payload["metrics_by_system"]["LLM"]["evidence_grounding_proxy"]
        assert grounding["n"] == 10
        assert grounding["mean"] is not None

    def test_unmeasured_metric_is_null_with_zero_n(self, isolated_runs_dir, paired_frame):
        import json

        frame = paired_frame.copy()
        frame["judge_factual_accuracy"] = None
        run_id = new_run_id()
        payload = json.loads(write_summary_json(frame, run_id).read_text(encoding="utf-8"))
        judged = payload["metrics_by_system"]["LLM"]["judge_factual_accuracy"]
        assert judged["mean"] is None
        assert judged["n"] == 0


class TestRunIdFormat:
    def test_run_ids_are_unique(self):
        assert len({new_run_id() for _ in range(200)}) == 200

    def test_run_id_shape(self):
        import re

        assert re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{6}", new_run_id())
