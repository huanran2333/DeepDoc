"""The offline scorer exposes current validation and scoring commands."""

from __future__ import annotations

import json

import pytest

from evaluation.offline.cli import main
from evaluation.offline.raw import RawResultError, load_raw_batch
from evaluation.runner import Store, main as run_e2


def test_scoring_cli_exposes_only_current_modes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "{validate,score,score-fixture}" in help_text
    assert "baseline-rescore" not in help_text


def test_runner_exposes_only_current_modes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        run_e2(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "{validate,mock,formal}" in help_text
    assert "baseline_recovery" not in help_text
    assert "--recovery-of" not in help_text
    assert "--diagnostics" not in help_text
    assert "--authorized-local-run" not in help_text


def test_old_raw_schema_is_not_scored(tmp_path) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "run_manifest.json").write_text(
        json.dumps({"schema_version": "deepdoc-e2-raw-v1", "batch_id": "batch", "mode": "formal"}),
        encoding="utf-8",
    )
    (batch / "cases.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(RawResultError, match="Unsupported E2 manifest schema"):
        load_raw_batch(batch, identity_path=tmp_path / "identity.json", dataset_root=tmp_path)


def test_current_runner_can_create_a_batch_manifest(tmp_path) -> None:
    store = Store(tmp_path / "batch")
    store.begin({"selected_cases": []}, mode="mock")
    manifest = json.loads(store.manifest.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "deepdoc-e2-raw-v2"
    assert "evaluation/runner.py" in manifest["runner_files_sha256"]
