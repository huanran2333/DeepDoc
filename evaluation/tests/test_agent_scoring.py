from evaluation.agent_dataset import load_cases
from evaluation.agent_scoring import score_case, semantic_judge


def test_judge_failure_is_not_agent_failure():
    case = load_cases(case_id="qa-01")[0]
    judge = semantic_judge(case, {"answer": "x"}, lambda _: "not json")
    score = score_case(case, {"status": "failed"}, {"first_steps.md": 1}, judge)
    assert judge["status"] == "judge_error"
    assert score["pass"] is None and score["needs_review"]


def test_fixed_partial_coverage_formula():
    case = load_cases(case_id="qa-01")[0]
    answer = {"status": "completed", "sources": [{"document_id": 1, "status": "available"}],
              "source_evidence_ids": ["abc"], "citation_refs": {"[1]": "abc"}, "evidence": []}
    judge = {"status": "ok", "point_labels": ["supported", "partial"],
             "citation_supported": [True], "abstained": False, "correctness": 0.9,
             "explanation": ""}
    result = score_case(case, answer, {"first_steps.md": 1}, judge)
    assert result["partial_coverage"] == 0.75
    assert result["pass"] is False
