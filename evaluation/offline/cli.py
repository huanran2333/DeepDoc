"""Offline E3 CLI. Raw bytes are read-only; scores live outside E2 batches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from evaluation.offline.observation import build_observations
from evaluation.offline.raw import RawResultError, _bytes, load_raw_batch
from evaluation.offline.judges import (
    PROMPT_SHA256_V13,
    PROMPT_VERSION,
    PROMPT_VERSION_CITATION_STATEMENT,
    HTTPJudgeClient,
    Judge,
)
from evaluation.offline.models import CORE_METRICS, CaseScore
from evaluation.offline.scoring import (
    PASS_POLICY_VERSION,
    PASS_POLICY_VERSION_V2,
    RUBRIC_VERSION_V13,
    SCORER_VERSION_V13,
    STRICT_V13,
    TASK_SUCCESS_V1,
    TASK_SUCCESS_V2,
    score_observation,
)
from evaluation.model_config import judge_configuration


PERFORMANCE = (
    ("wall_time_mean", "wall_ms", "mean"),
    ("wall_time_median", "wall_ms", "median"),
    ("wall_time_p95", "wall_ms", "p95"),
    ("ttft_mean", "ttft_ms", "mean"),
    ("ttft_p95", "ttft_ms", "p95"),
    ("tool_calls_mean", "tool_calls", "mean"),
    ("llm_calls_mean", "llm_calls", "mean"),
    ("input_tokens_mean", "input_tokens", "mean"),
    ("output_tokens_mean", "output_tokens", "mean"),
    ("tokens_mean", "total_tokens", "mean"),
    ("tokens_p95", "total_tokens", "p95"),
    ("tokens_total", "total_tokens", "sum"),
)


def _stat(values: list[float], operation: str) -> float | None:
    if not values:
        return None
    if operation == "median":
        return statistics.median(values)
    if operation == "p95":
        return (statistics.quantiles(values, n=100, method="inclusive")[94]
                if len(values) > 1 else values[0])
    if operation == "sum":
        return sum(values)
    return statistics.mean(values)


def _metric_summary(rows: list[dict], name: str) -> dict:
    by_case: dict[str, list[float]] = defaultdict(list)
    statuses: Counter[str] = Counter()
    for row in rows:
        result = row["metrics"][name]
        statuses[result["status"]] += 1
        if result["status"] == "scored":
            by_case[row["case_id"]].append(result["value"])
    return {"macro_mean": _stat([statistics.mean(values) for values in by_case.values()], "mean"),
            "applicable_attempts": len(rows) - statuses["not_applicable"],
            "scored_attempts": statuses["scored"], "scored_cases": len(by_case),
            **{status: statuses[status] for status in
               ("not_applicable", "not_measurable", "judge_error", "blocked")}}


def _decision_summary(rows: list[dict], key: str) -> dict:
    states = Counter(row[key]["status"] for row in rows)
    decided = states["pass"] + states["fail"]
    return {"pass_count": states["pass"], "fail_count": states["fail"],
            "undetermined_count": states["undetermined"],
            "decided_pass_rate": states["pass"] / decided if decided else None,
            "decision_coverage": decided / len(rows) if rows else None}


def aggregate(scores: list[dict]) -> dict:
    policies = {row.get("pass_policy", "strict_v13") for row in scores}
    if len(policies) > 1:
        raise ValueError("Cannot aggregate CaseScores with different pass policies")
    policy = next(iter(policies), "strict_v13")
    if policy not in {"strict_v13", "task_success_v1", "task_success_v2"}:
        raise ValueError("Unknown E3 pass policy")
    if policy in {"task_success_v1", "task_success_v2"} and any(
        row.get("strict_pass") is None for row in scores
    ):
        raise ValueError("Task Success CaseScore has no Strict decision")
    rows_with_strict = [{**row, "strict_pass": row["pass"] if policy == "strict_v13"
                         else row["strict_pass"]} for row in scores]
    by_category: dict[str, list[dict]] = defaultdict(list)
    allowed = {"qa", "extraction", "comparison", "analysis", "followup", "edge"}
    for row in rows_with_strict:
        category = row.get("category") or row["identity"].get("category")
        if category not in allowed:
            if row["identity"].get("fixture_only"):
                category = "fixture_unmapped"
            else:
                raise ValueError(f"Unmatched E1 Case category: {row['case_id']}")
        elif row["identity"].get("category") != category:
            raise ValueError(f"E1 Case category mismatch: {row['case_id']}")
        by_category[category].append(row)
    quality = {name: _metric_summary(scores, name) for name in CORE_METRICS}
    performance = {}
    for label, field, operation in PERFORMANCE:
        values, sources = [], set()
        missing: Counter[str] = Counter()
        for row in scores:
            captured = row.get("performance_metrics", {}).get(field) or {}
            if captured.get("status") == "scored" and type(captured.get("value")) in (int, float):
                values.append(captured["value"])
                source = (captured.get("details") or {}).get("source")
                if source:
                    sources.add(source)
            else:
                missing[(captured.get("details") or {}).get("reason") or
                        captured.get("status") or "not_captured"] += 1
        performance[label] = {"value": _stat(values, operation), "observed": len(values),
                              "total": len(scores), "coverage": len(values) / len(scores)
                              if scores else None, "missing_reasons": dict(missing),
                              "sources": sorted(sources)}
    latency: dict[str, list[float]] = defaultdict(list)
    tool_counts: Counter[str] = Counter()
    for row in scores:
        data = row.get("performance_metrics") or {}
        tool_counts.update(data.get("tool_call_counts") or {})
        for tool, values in (data.get("tool_latency_ms") or {}).items():
            latency[tool].extend(values)
    performance["tool_latency"] = {
        tool: {"calls": count, "observed_latency_calls": len(latency[tool]),
               "mean_ms": _stat(latency[tool], "mean"), "p95_ms": _stat(latency[tool], "p95")}
        for tool, count in tool_counts.items()}
    return {"schema_version": "e3-summary-v1.3", "attempt_count": len(scores),
            "case_count": len({row["case_id"] for row in scores}), "quality": quality,
            "pass_policy": policy, "pass": _decision_summary(rows_with_strict, "pass"),
            "strict_pass": _decision_summary(rows_with_strict, "strict_pass"),
            "performance": performance,
            "retrieval": {name: {"scored": sum(row.get("retrieval_metrics", {}).get(name, {}).get("status") == "scored"
                                                  for row in scores),
                                  "not_measurable": sum(row.get("retrieval_metrics", {}).get(name, {}).get("status") == "not_measurable"
                                                        for row in scores)}
                          for name in ("hit_at_k", "recall_at_k", "complete_evidence_at_k",
                                       "mrr", "retrieval_latency_ms", "expected_point_coverage")},
            "by_category": {category: {"case_count": len({row["case_id"] for row in rows}),
                                       "attempt_count": len(rows),
                                       "quality": {name: _metric_summary(rows, name) for name in CORE_METRICS},
                                       "pass": dict(Counter(row["pass"]["status"] for row in rows)),
                                       "strict_pass": dict(Counter(row["strict_pass"]["status"] for row in rows))}
                            for category, rows in by_category.items()}}

def _now() -> str:
    return datetime.now(UTC).isoformat()


def _write(path: Path, value: object, *, lines: bool = False) -> None:
    data = ("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in value)
            if lines else str(value) if path.suffix == ".md" else
            json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + ".t")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _code_identity() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True, timeout=5).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                capture_output=True, text=True, check=True, timeout=5).stdout
        diff = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=root,
                              capture_output=True, check=True, timeout=10).stdout
        return {"head": head, "dirty": bool(status),
                "status_sha256": hashlib.sha256(status.encode()).hexdigest(),
                "tracked_diff_sha256": hashlib.sha256(diff).hexdigest()}
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {"head": None, "dirty": None, "status_sha256": None,
                "reason": "git_worktree_identity_unavailable"}


def _raw_identity(batch: dict) -> str:
    return hashlib.sha256(json.dumps(batch["raw_file_hashes"],
                                   sort_keys=True).encode()).hexdigest()


def _verify_raw(batch: dict) -> None:
    for name, expected in batch["raw_file_hashes"].items():
        if hashlib.sha256(_bytes(batch["root"], name, {})).hexdigest() != expected:
            raise RawResultError("E2 Raw changed during E3 scoring")


def score_batch(batch_dir: Path, *, identity_path: Path, dataset_root: Path,
                judge: Judge, output_root: Path, allow_fixture: bool = False,
                resume_scoring: Path | None = None, citation_version: str = "v1.3",
                case_id: str | None = None,
                pass_policy: str = TASK_SUCCESS_V2) -> Path:
    if citation_version != "v1.3":
        raise ValueError("Unsupported citation scoring version")
    if pass_policy not in {STRICT_V13, TASK_SUCCESS_V1, TASK_SUCCESS_V2}:
        raise ValueError("Unsupported E3 pass policy")
    scorer_version = SCORER_VERSION_V13
    rubric_version = RUBRIC_VERSION_V13
    batch = load_raw_batch(batch_dir, identity_path=identity_path, dataset_root=dataset_root)
    observations = build_observations(batch)
    if case_id is not None:
        observations = [row for row in observations if row["identity"]["case_id"] == case_id]
        if len(observations) != 1:
            raise RawResultError("Scored target Case ID missing or ambiguous")
    mode = batch["run_manifest"]["mode"]
    if mode in {"mock", "fixture"} and not allow_fixture:
        raise PermissionError("Mock Raw is fixture-only")
    if mode not in {"mock", "fixture"} and any(
            not row["formal_gold_scoring_allowed"] for row in observations):
        raise PermissionError("Formal E1 corpus/Gold eligibility is not satisfied")
    if mode not in {"mock", "fixture"} and any(row["capture"]["raw_index_status"] != "complete"
                              for row in observations):
        raise RawResultError("Incomplete E2 Raw index cannot be scored as complete")
    source = batch["run_manifest"]["batch_id"]
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    pinned = {"schema_version": f"e3-{citation_version}-scoring-progress", "source_run_id": source,
              "raw_sha256": _raw_identity(batch),
              "benchmark_hash": batch["e1"]["identity_sha256"],
              "scoring_mode": "standard",
              "scorer_version": scorer_version, "rubric_version": rubric_version,
              "pass_policy": pass_policy, "pass_policy_version": (
                  PASS_POLICY_VERSION_V2 if pass_policy == TASK_SUCCESS_V2 else PASS_POLICY_VERSION),
              "judge_model": judge.model, "judge_prompt_sha256": (PROMPT_SHA256_V13),
              "selected_case_id": case_id,
              "attempt_ids": [row["identity"]["attempt_id"] for row in observations]}
    if resume_scoring is None:
        directory = output_root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
        directory.mkdir(exist_ok=False)
        (directory / "case_scores").mkdir()
        started = _now()
        _write(directory / "progress.json", {**pinned, "started_at": started, "status": "running"})
    else:
        directory = Path(resume_scoring).resolve(strict=True)
        if directory.parent != output_root or (directory / "score_manifest.json").exists():
            raise RawResultError("Invalid or finalized E3 resume directory")
        progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
        if any(progress.get(key) != value for key, value in pinned.items()):
            raise RawResultError("E3 resume scorer, Gold or Raw identity mismatch")
        started = progress["started_at"]
    judge.audit_path = directory / "judge_calls.jsonl"
    scores = []
    for index, observation in enumerate(observations):
        filename = f"{index:03d}.json"
        path = directory / "case_scores" / filename
        if path.exists():
            score = CaseScore.model_validate_json(path.read_bytes()).model_dump(by_alias=True)
            if (score["case_id"] != observation["identity"]["case_id"] or
                    score["run_id"] != observation["identity"]["run_id"] or
                    score["identity"].get("raw_file_hashes") != observation["identity"]["raw_file_hashes"] or
                    score["pass_policy"] != pass_policy):
                raise RawResultError("Saved CaseScore identity mismatch")
        else:
            judge.context = {"case_id": observation["identity"]["case_id"],
                             "run_id": observation["identity"]["run_id"]}
            score = score_observation(observation, judge, allow_fixture=allow_fixture,
                                      citation_version=citation_version,
                                      pass_policy=pass_policy).model_dump(by_alias=True)
            _write(path, score)
        scores.append(score)
        _write(directory / "progress.json", {**pinned, "started_at": started,
                                             "status": "running", "completed_count": len(scores)})
    summary = aggregate(scores)
    summary["raw_attempt_count"] = len(batch["attempts"])
    summary["unscored_attempt_count"] = len(batch["attempts"]) - len(scores)
    manifest = {"schema_version": f"e3-score-manifest-{citation_version}", "scoring_id": directory.name,
                "source_run_id": source, "raw_sha256": pinned["raw_sha256"],
                "selected_case_id": case_id,
                "raw_file_sha256": batch["raw_file_hashes"],
                "benchmark_id": batch["e1"]["identity"].get("version"),
                "benchmark_hash": batch["e1"]["identity_sha256"],
                "corpus_hash": batch["run_manifest"]["dataset"].get("corpus_manifest_sha256"),
                "scorer_version": scorer_version, "rubric_version": rubric_version,
                "pass_policy": pass_policy, "pass_policy_version": (
                    PASS_POLICY_VERSION_V2 if pass_policy == TASK_SUCCESS_V2 else PASS_POLICY_VERSION),
                "citation_method": "sentence_level_ai4sec_inspired",
                "judge_model": judge.model, "judge_prompt_versions": {"fact_abstention": PROMPT_VERSION,
                    "citation_statement": PROMPT_VERSION_CITATION_STATEMENT,
                    "citation_claims": "e3-v1.3-claims-3"},
                "judge_prompt_sha256": pinned["judge_prompt_sha256"], "started_at": started,
                "finished_at": _now(), "code": _code_identity(), "score_count": len(scores),
                "fixture_only": mode in {"mock", "fixture"}}
    _verify_raw(batch)
    _write(directory / "scores.jsonl", scores, lines=True)
    _write(directory / "summary.json", summary)
    report = (f"# DeepDoc E3 {citation_version} offline report\n\n" +
              f"Source batch: `{source}`\n\nScorer: `{scorer_version}`; rubric: `{rubric_version}`\n\n"
              f"Fixture only: `{mode in {'mock', 'fixture'}}`\n\n"
              f"Cases: {summary['case_count']}; attempts: {summary['attempt_count']}\n\n"
              f"Pass policy: `{pass_policy}`. Task/primary pass: {summary['pass']['pass_count']}; "
              f"fail: {summary['pass']['fail_count']}; "
              f"undetermined: {summary['pass']['undetermined_count']}. "
              f"Strict v1.3 pass: {summary['strict_pass']['pass_count']}.\n\n"
              "Quality macro means and missingness are in `summary.json`. "
              "Every CaseScore and Judge audit is in `scores.jsonl`.\n")
    _write(directory / "report.md", report)
    _verify_raw(batch)
    _write(directory / "score_manifest.json", manifest)  # Finalization marker, always last.
    return directory


class _NoCallClient:
    def invoke(self, **_kwargs: object) -> tuple[str, dict | None]:
        raise AssertionError("Mock fixture acceptance must not invoke a real Judge")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepDoc E3 v1.3 offline scorer")
    parser.add_argument("mode", choices=["validate", "score", "score-fixture"])
    parser.add_argument("batch", type=Path)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume-scoring", type=Path)
    parser.add_argument("--citation-version", choices=["v1.3"], default="v1.3")
    parser.add_argument("--pass-policy", choices=[STRICT_V13, TASK_SUCCESS_V1, TASK_SUCCESS_V2],
                        default=TASK_SUCCESS_V2)
    parser.add_argument("--case-id", help="Score one existing target-turn Case only")
    args = parser.parse_args(argv)
    if args.mode == "validate":
        batch = load_raw_batch(args.batch, identity_path=args.identity, dataset_root=args.dataset_root)
        observations = build_observations(batch)
        print(json.dumps({"source_run_id": batch["run_manifest"]["batch_id"],
                          "attempt_count": len(batch["attempts"]), "target_turn_count": len(observations),
                          "formal_gold_eligible": sum(row["formal_gold_scoring_allowed"] for row in observations)}))
        return 0
    if args.mode == "score-fixture":
        judge = Judge(_NoCallClient(), model="offline-fixture-no-model")
    else:
        config = judge_configuration()
        judge = Judge(HTTPJudgeClient(base_url=config.base_url, api_key=config.api_key),
                      model=config.model, provider=config.provider)
    root = args.output_root or Path(__file__).resolve().parent.parent / "runs" / args.batch.name / "scoring"
    destination = score_batch(args.batch, identity_path=args.identity, dataset_root=args.dataset_root,
                              judge=judge, output_root=root, allow_fixture=args.mode == "score-fixture",
                              resume_scoring=args.resume_scoring,
                              citation_version=args.citation_version, case_id=args.case_id,
                              pass_policy=args.pass_policy)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
