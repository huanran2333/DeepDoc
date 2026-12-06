from evaluation.agent_dataset import CATEGORIES, dataset_identity, load_cases


def test_pinned_public_dataset_has_all_five_categories_and_evidence():
    cases = load_cases()
    assert len(cases) == 25
    assert {case.category for case in cases} == CATEGORIES
    assert dataset_identity()["corpus_commit"]
    assert len(load_cases(category="qa")) == 6
    assert load_cases(case_id="qa-01")[0].question.startswith("Where")
