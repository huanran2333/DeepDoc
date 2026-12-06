"""Pinned, human-authored public Agent benchmark."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus" / "fastapi_v1"
CASES = ROOT / "benchmarks" / "fastapi_agent_v1.jsonl"
KNOWLEDGE_BASES = {
    "core": frozenset({"first_steps.md", "path_params.md", "query_params.md", "request_body.md"}),
    "advanced": frozenset({"oauth2_jwt.md", "sql_databases.md"}),
}
CATEGORIES = frozenset({"qa", "summary", "compare", "followup", "edge"})


@dataclass(frozen=True)
class AgentCase:
    id: str
    category: str
    kb: str
    question: str
    documents: tuple[str, ...]
    key_points: tuple[dict, ...]
    turns: tuple[dict, ...]
    answerability: str
    absence_reason: str | None

    @classmethod
    def parse(cls, value: dict) -> "AgentCase":
        return cls(
            id=value["id"], category=value["category"], kb=value["kb"],
            question=value["question"], documents=tuple(value["documents"]),
            key_points=tuple(value["key_points"]), turns=tuple(value.get("turns", [])),
            answerability=value.get("answerability", "answerable"),
            absence_reason=value.get("absence_reason"),
        )


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(*, category: str | None = None, case_id: str | None = None, version: str = "v1",
               dataset_root: Path | None = None) -> list[AgentCase] | list[V2AgentCase]:
    if version == "v2":
        return load_v2_cases(dataset_root=dataset_root, category=category, case_id=case_id)
    if version != "v1":
        raise ValueError(f"Unknown dataset version: {version}")
    """Validate original bytes, corpus scope and every human-authored evidence line."""
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    if manifest["license"] != "MIT" or len(manifest["commit"]) != 40:
        raise ValueError("Unpinned or unlicensed corpus")
    for filename, identity in manifest["files"].items():
        path = CORPUS / filename
        if path.name != filename or file_hash(path) != identity["sha256"]:
            raise ValueError(f"Corpus hash mismatch: {filename}")
    parsed = [AgentCase.parse(json.loads(line)) for line in CASES.read_text(encoding="utf-8").splitlines() if line]
    if len(parsed) != 25 or len({case.id for case in parsed}) != len(parsed):
        raise ValueError("Formal benchmark must contain 25 unique human-reviewed cases")
    if {case.category for case in parsed} != CATEGORIES:
        raise ValueError("Formal benchmark must cover five categories")
    for case in parsed:
        if not case.id or case.category not in CATEGORIES or case.kb not in KNOWLEDGE_BASES:
            raise ValueError(f"Invalid case identity: {case.id}")
        if not case.question.strip() or not set(case.documents) <= KNOWLEDGE_BASES[case.kb]:
            raise ValueError(f"Invalid case document scope: {case.id}")
        if case.answerability == "answerable" and (not case.key_points or not case.documents):
            raise ValueError(f"Missing gold facts: {case.id}")
        if case.answerability == "unanswerable" and (case.key_points or not case.absence_reason):
            raise ValueError(f"Invalid abstention case: {case.id}")
        for turn in case.turns:
            if turn.get("kb") not in KNOWLEDGE_BASES or not turn.get("question", "").strip():
                raise ValueError(f"Invalid prior turn: {case.id}")
        for point in case.key_points:
            filename, number = point["doc"], point["line"]
            if filename not in case.documents or not isinstance(number, int) or number < 1:
                raise ValueError(f"Invalid evidence mapping: {case.id}")
            lines = (CORPUS / filename).read_text(encoding="utf-8").splitlines()
            if number > len(lines) or not lines[number - 1].strip():
                raise ValueError(f"Missing evidence line: {case.id}:{filename}:{number}")
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    selected = [case for case in parsed if (category is None or case.category == category)
                and (case_id is None or case.id == case_id)]
    if not selected:
        raise ValueError("No cases matched")
    return selected


def dataset_identity(*, version: str = "v1") -> dict:
    if version == "v2":
        return json.loads(V2_IDENTITY.read_text(encoding="utf-8"))
    if version != "v1":
        raise ValueError(f"Unknown dataset version: {version}")
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    return {
        "dataset_sha256": file_hash(CASES), "corpus_commit": manifest["commit"],
        "corpus_files_sha256": {name: value["sha256"] for name, value in manifest["files"].items()},
    }




# E1 v2 candidate data uses the same evaluation loader; the v1 defaults above
# remain unchanged for historical benchmarks.
V2_LOCAL = ROOT / "v2_local"
V2_IDENTITY = ROOT / "benchmarks" / "deepdoc_agent_v2_identity.json"
V2_CATEGORIES = frozenset({"qa", "extraction", "comparison", "analysis", "followup", "edge"})
V2_RESULT_KINDS = frozenset({"answer", "extraction", "comparison", "analysis"})


@dataclass(frozen=True)
class V2AgentCase:
    """Preserve the full approved candidate schema for E2 without v1 field loss."""

    data: dict

    @property
    def id(self) -> str:
        return self.data["id"]

    @property
    def category(self) -> str:
        return self.data["category"]

    @property
    def question(self) -> str:
        return self.data["question"]

    @property
    def formal_run_eligible(self) -> bool:
        return self.data["_formal_run_eligible"]


def _v2_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _v2_refs(value: object, limit: int, case_id: str, key: str = "root") -> None:
    if isinstance(value, dict):
        for name, child in value.items():
            if name in {"evidence_indexes", "supporting_fact_indexes"}:
                if not isinstance(child, list) or not all(type(i) is int and i >= 0 for i in child):
                    raise ValueError(f"Invalid {name}: {case_id}:{key}")
                # Fact indexes are checked against the case's facts at call site.
                if name == "evidence_indexes" and any(i >= limit for i in child):
                    raise ValueError(f"Evidence index out of range: {case_id}:{key}")
            _v2_refs(child, limit, case_id, f"{key}.{name}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _v2_refs(child, limit, case_id, f"{key}[{i}]")


def _v2_fact_refs(value: object, limit: int, case_id: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "supporting_fact_indexes" and any(i >= limit for i in child):
                raise ValueError(f"Fact index out of range: {case_id}")
            _v2_fact_refs(child, limit, case_id)
    elif isinstance(value, list):
        for child in value:
            _v2_fact_refs(child, limit, case_id)


def _v2_location(location: dict, file: dict, case_id: str) -> None:
    if not isinstance(location, dict):
        raise ValueError(f"Invalid evidence location: {case_id}")
    kind = location.get("type")
    props = file.get("properties", {})
    def positive(n: object, maximum: int) -> bool:
        return type(n) is int and 1 <= n <= maximum
    if kind == "pdf":
        valid = positive(location.get("physical_page"), props.get("physical_pages", 0))
        if valid and "extracted_text_start_char" in location:
            start, end = location["extracted_text_start_char"], location.get("extracted_text_end_char")
            valid = type(start) is int and type(end) is int and 0 <= start < end
    elif kind == "docx_paragraph":
        valid = positive(location.get("ordinal"), props.get("paragraphs", 0))
    elif kind == "pptx_slide":
        valid = positive(location.get("number"), props.get("slides", 0))
    elif kind == "source_line":
        start = location.get("start_line", location.get("line"))
        end = location.get("end_line", start)
        valid = positive(start, props.get("lines", 0)) and positive(end, props.get("lines", 0)) and start <= end
    elif kind == "source_line_range":
        start, end = location.get("start_line"), location.get("end_line")
        valid = positive(start, props.get("lines", 0)) and positive(end, props.get("lines", 0)) and start <= end
    elif kind == "csv_cell":
        valid = positive(location.get("row"), props.get("data_rows", 0)) and isinstance(location.get("column"), str) and bool(location["column"])
    elif kind == "xlsx_cell":
        import re
        sheets = {s["name"]: s for s in props.get("sheets", [])}
        match = re.fullmatch(r"([A-Z]+)([1-9][0-9]*)", str(location.get("cell", "")))
        if match and location.get("sheet") in sheets:
            col = 0
            for letter in match.group(1):
                col = col * 26 + ord(letter) - 64
            sheet = sheets[location["sheet"]]
            valid = col <= sheet["columns"] and int(match.group(2)) <= sheet["rows"]
        else:
            valid = False
    else:
        valid = False
    if not valid:
        raise ValueError(f"Evidence location out of range: {case_id}:{location}")


def load_v2_cases(*, dataset_root: Path | None = None, identity_path: Path | None = None,
                  case_id: str | None = None, category: str | None = None,
                  formal_only: bool = False) -> list[V2AgentCase]:
    """Validate pinned local v2 bytes and complete Gold references, without model calls."""
    root = Path(dataset_root) if dataset_root is not None else V2_LOCAL
    pinned_identity = Path(identity_path) if identity_path is not None else V2_IDENTITY
    identity = json.loads(pinned_identity.read_text(encoding="utf-8"))
    for relative, expected in identity["files_sha256"].items():
        path = root / relative
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"v2 asset hash mismatch: {relative}")
    materials = root / "review_materials"
    manifest = json.loads((materials / "corpus_manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if len(files) != 22 or len({f.get("stable_id") for f in files}) != 22:
        raise ValueError("v2 active corpus must contain 22 unique files")
    indexed = {f["stable_id"]: f for f in files}
    for f in files:
        stable = f["stable_id"]
        if f.get("path") != f"corpus/{stable}":
            raise ValueError(f"Invalid v2 corpus path: {stable}")
        source = root / "source_corpus" / ("synthetic" if stable.startswith("synthetic/") else "real") / (
            stable.removeprefix("synthetic/") if stable.startswith("synthetic/") else stable)
        if not source.is_file() or source.stat().st_size != f["bytes"] or file_hash(source) != f["sha256"]:
            raise ValueError(f"v2 corpus hash or size mismatch: {stable}")
    kb = {name: set(members) for name, members in manifest["knowledge_bases"].items()}
    if not kb or any(not members <= indexed.keys() for members in kb.values()):
        raise ValueError("Invalid v2 knowledge-base manifest")
    cases = _v2_rows(materials / "candidate_cases.jsonl")
    extracts = _v2_rows(materials / "evidence_source_extracts.jsonl")
    facts = _v2_rows(materials / "fact_support_review.jsonl")
    if (identity["case_count"] != 28 or identity["evidence_count"] != 90 or
            len(cases) != identity["case_count"] or len(extracts) != identity["evidence_count"] or
            len(facts) != identity["fact_count"] or len({c.get("id") for c in cases}) != len(cases)):
        raise ValueError("Invalid v2 case, evidence, or fact count")
    result = []
    for case in cases:
        cid = case["id"]
        kb_key = case.get("knowledge_base", {}).get("key")
        declared = case.get("knowledge_base", {}).get("all_documents")
        allowed, gold, distractors = (case.get(k) for k in ("allowed_documents", "gold_documents", "distractor_documents"))
        if (not isinstance(cid, str) or not cid.startswith("v2-") or
                case.get("category") not in V2_CATEGORIES or not isinstance(case.get("question"), str) or
                not case["question"].strip() or kb_key not in kb or not isinstance(declared, list) or
                set(declared) != kb[kb_key] or any(not isinstance(v, list) or len(v) != len(set(v))
                                                      for v in (allowed, gold, distractors)) or
                not set(allowed) <= set(declared) or not set(gold) <= set(allowed) or
                not set(distractors) <= set(declared) or set(gold) & set(distractors)):
            raise ValueError(f"Invalid v2 document scope: {cid}")
        contract = case.get("tool_behavior")
        if not isinstance(contract, dict):
            raise ValueError(f"Missing v2 tool contract: {cid}")
        if set(contract) != {"expect_tools", "expect_any_tools", "forbid_tools",
                             "document_checks", "history_reuse", "runtime_checks"}:
            raise ValueError(f"Invalid v2 tool contract keys: {cid}")
        for name in ("expect_tools", "expect_any_tools", "forbid_tools"):
            values = contract[name]
            if (not isinstance(values, list) or len(values) != len(set(values))
                    or any(not isinstance(v, str) or not v or len(v) > 80 for v in values)):
                raise ValueError(f"Invalid v2 tool assertion: {cid}:{name}")
        doc_checks = contract["document_checks"]
        if not isinstance(doc_checks, dict) or set(doc_checks) != {
            "required_evidence_documents", "forbidden_documents"
        }:
            raise ValueError(f"Invalid v2 document checks: {cid}")
        for name in ("required_evidence_documents", "forbidden_documents"):
            values = doc_checks[name]
            if (not isinstance(values, list) or len(values) != len(set(values))
                    or not set(values) <= indexed.keys()):
                raise ValueError(f"Invalid v2 document assertion: {cid}:{name}")
        if not set(doc_checks["required_evidence_documents"]) <= set(allowed):
            raise ValueError(f"Required evidence is outside allowed scope: {cid}")
        if not isinstance(contract["history_reuse"], dict) or type(
                contract["history_reuse"].get("required")) is not bool:
            raise ValueError(f"Invalid v2 history assertion: {cid}")
        if not isinstance(contract["runtime_checks"], dict) or any(
                type(value) is not bool for value in contract["runtime_checks"].values()):
            raise ValueError(f"Invalid v2 runtime assertion: {cid}")
        evidence = case.get("candidate_gold_evidence")
        key_facts = case.get("key_facts")
        if not isinstance(evidence, list) or not isinstance(key_facts, list):
            raise ValueError(f"Invalid v2 Gold: {cid}")
        requirements = case.get("scoring_requirements", {})
        if not isinstance(requirements, dict):
            raise ValueError(f"Invalid v2 scoring requirements: {cid}")
        expectation = requirements.get("citation_expectation", "optional")
        if expectation not in {"optional", "required_for_factual_claims", "not_applicable"}:
            raise ValueError(f"Invalid v2 citation expectation: {cid}")
        for fact in key_facts:
            refs = fact.get("evidence_indexes")
            if (not isinstance(fact.get("statement"), str) or not fact["statement"].strip() or
                    fact.get("value_origin") not in {"direct", "calculated", "unit_conversion", "inferred"} or
                    not isinstance(refs, list) or not refs or len(refs) != len(set(refs))):
                raise ValueError(f"Invalid v2 key fact: {cid}")
        for ev in evidence:
            document = ev.get("document")
            if document not in set(gold) | set(allowed) or document not in indexed:
                raise ValueError(f"Invalid v2 Evidence document: {cid}")
            _v2_location(ev.get("location"), indexed[document], cid)
        _v2_refs(case, len(evidence), cid)
        _v2_fact_refs(case, len(key_facts), cid)
        def validate_structured_fact_indexes(value: object) -> None:
            if isinstance(value, dict):
                if "fact_index" in value and (type(value["fact_index"]) is not int or
                                              not 0 <= value["fact_index"] < len(key_facts)):
                    raise ValueError(f"Invalid structured fact index: {cid}")
                for child in value.values():
                    validate_structured_fact_indexes(child)
            elif isinstance(value, list):
                for child in value:
                    validate_structured_fact_indexes(child)
        validate_structured_fact_indexes(case.get("structured_gold"))
        kind = case.get("expected_result_kind")
        structured = case.get("structured_gold")
        required_kind = {"extraction": "extraction", "comparison": "comparison",
                         "analysis": "analysis"}.get(case["category"], "answer")
        if kind != required_kind:
            raise ValueError(f"Invalid v2 category/result kind: {cid}")
        if kind not in V2_RESULT_KINDS or (structured is not None and structured.get("kind") != kind):
            raise ValueError(f"Invalid v2 structured kind: {cid}")
        if kind != "answer" and (not isinstance(case.get("structured_expectations"), dict) or not isinstance(structured, dict)):
            raise ValueError(f"Missing v2 structured Gold: {cid}")
        if isinstance(structured, dict) and not set(structured.get("target_documents", [])) <= set(allowed):
            raise ValueError(f"Invalid structured targets: {cid}")
        if case.get("answerability") not in {"answerable", "partial", "unanswerable"}:
            raise ValueError(f"Invalid v2 answerability: {cid}")
        if case["answerability"] == "unanswerable" and not (case.get("absence_reason") or case.get("absence_basis")):
            raise ValueError(f"Missing abstention basis: {cid}")
        turns = case.get("turns")
        if not isinstance(turns, list) or any(not isinstance(t, dict) or not isinstance(t.get("user"), str)
                                             or not t["user"].strip() for t in turns):
            raise ValueError(f"Invalid v2 turns: {cid}")
        if case["category"] == "followup":
            contract = case.get("conversation_contract") or {}
            if (len(turns) != 2 or turns[0].get("scored") is not False or
                    turns[1].get("scored") is not True or turns[1]["user"] != case["question"] or
                    any("assistant" in turn for turn in turns) or
                    "fixed_history_template" in case or
                    contract.get("history_source") != "real_prior_run_same_session_checkpoint"):
                raise ValueError(f"Invalid real multi-turn setup: {cid}")
        if case["category"] == "edge":
            setup = case.get("system_setup")
            if not isinstance(setup, dict):
                raise ValueError(f"Missing boundary setup: {cid}")
            selected = setup.get("scored_turn_selected_documents")
            if selected is not None and (not isinstance(selected, list) or not set(selected) <= set(allowed)):
                raise ValueError(f"Invalid selected-document scope: {cid}")
        for turn in turns:
            if turn.get("history_source") is not None and turn["history_source"] not in indexed:
                raise ValueError(f"Invalid history source: {cid}")
        rows = [e for e in extracts if e.get("case_id") == cid]
        checks = [f for f in facts if f.get("case_id") == cid]
        if {e.get("evidence_index") for e in rows} != set(range(len(evidence))) or len(rows) != len(evidence):
            raise ValueError(f"Invalid evidence index: {cid}")
        if {f.get("fact_index") for f in checks} != set(range(len(key_facts))) or len(checks) != len(key_facts):
            raise ValueError(f"Invalid fact index: {cid}")
        for i, ev in enumerate(evidence):
            row = next(r for r in rows if r["evidence_index"] == i)
            if row.get("document") != ev.get("document") or row.get("original_location") != ev.get("location"):
                raise ValueError(f"Evidence mapping mismatch: {cid}:{i}")
            _v2_location(row.get("source_excerpt_locator"), indexed[ev["document"]], cid)
        for i, fact in enumerate(key_facts):
            row = next(r for r in checks if r["fact_index"] == i)
            if row.get("evidence_indexes") != fact.get("evidence_indexes"):
                raise ValueError(f"Fact mapping mismatch: {cid}:{i}")
        # All conditions are necessary, and loading never upgrades source rights.
        formally_eligible = bool(manifest.get("formal_dataset") and
                                 all(indexed[name].get("formal_run_eligible") for name in set(allowed)))
        result.append(V2AgentCase({**case, "_formal_run_eligible": formally_eligible}))
    if category is not None and category not in V2_CATEGORIES:
        raise ValueError(f"Unknown v2 category: {category}")
    selected = [c for c in result if (case_id is None or c.id == case_id)
                and (category is None or c.category == category) and (not formal_only or c.formal_run_eligible)]
    if not selected and not formal_only:
        raise ValueError("No v2 cases matched")
    return selected
