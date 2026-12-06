import json

import pytest

from evaluation.agent_benchmark import _safe_test_database, _write_report


def test_evaluation_rejects_application_database(monkeypatch):
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:55432/deepdoc")
    with pytest.raises(ValueError, match="dedicated"):
        _safe_test_database()


def test_report_is_written_atomically_and_separates_judge_error(tmp_path):
    record = {"id": "qa-01", "category": "qa", "answerability": "answerable",
              "observation": {"status": "completed", "elapsed_wall_ms": 3},
              "score": {"pass": None, "needs_review": True,
                        "judge": {"status": "judge_error", "error_type": "ValueError"},
                        "oracle": {"tool_calls": 0}}}
    _write_report(tmp_path, {"dataset": {"dataset_sha256": "test"}, "code_commit": "test"}, [record])
    summary = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["metrics"]
    assert summary["judge_errors"] == 1
    assert summary["execution_errors"] == 0
    assert summary["pass_rate"] is None
    assert len((tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 1
