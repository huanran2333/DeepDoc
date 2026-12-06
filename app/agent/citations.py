"""Verify final Agent citation IDs against current authorized source text."""

import re
from dataclasses import asdict

from sqlalchemy.orm import Session, sessionmaker

from app.agent.runtime import DocumentAccessError, DocumentRuntime
from app.db.models import AgentEvidence, AgentRun, ChatMessage

EVIDENCE_REF = re.compile(r"\[evidence:([^\]]+)\]")
VALID_ID = re.compile(r"[0-9a-fA-F-]{36}\Z")
SHORT_REF = re.compile(r"\[([1-9][0-9]*)\]")
LEGACY_SHORT_REF = re.compile(r"\[([0-9a-f]{16}):([1-9][0-9]*)\]", re.IGNORECASE)
CITATION_SHAPE = re.compile(r"\[[^\[\]\n]{1,80}\]|【[^】\n]{1,80}】")
DOCUMENT_NAME = re.compile(r"\b[\w.-]+\.(?:pdf|docx|md|txt)\b", re.IGNORECASE)
NAME_TOKENS = re.compile(r"[a-z0-9]+")
GENERIC_NAME_TOKENS = {"document", "tutorial", "guide", "readme", "intro", "chapter", "section", "file"}


def unsupported_scope_citations(
    question: str, runtime: DocumentRuntime, *, session_id: int,
    current_run_id: str, sources: list[dict],
) -> bool:
    """Identify a narrow, provable absent-document request with ornamental cites.

    The request must explicitly ask for a current-KB source. A filename in the
    request, or a unique cited document from this Thread's earlier KB, identifies
    the target. A complete *current* ready-document list proves its absence.
    Existing source quotes that actually discuss this target's absence are left
    intact; this is a conservative relevance check, not a semantic Judge.
    """
    lower = question.casefold()
    current_scope = ((re.search(r"\bcurrent\b", lower) is not None and "knowledge base" in lower)
                     or ("当前" in question and "知识库" in question))
    asks_for_source = (re.search(r"\b(?:quote|cite|citation|source)\b", lower) is not None
                       or any(word in question for word in ("引用", "原文", "摘录", "来源")))
    if not current_scope or not asks_for_source:
        return False

    explicit_titles = set(DOCUMENT_NAME.findall(question))
    with runtime.sessions() as db:
        current = db.get(AgentRun, current_run_id)
        if current is None or current.user_id != runtime.user_id or current.session_id != session_id:
            return False
        historical_titles: set[str] = set()
        if not explicit_titles:
            prior = db.query(AgentRun).filter(
                AgentRun.user_id == runtime.user_id,
                AgentRun.session_id == session_id,
                AgentRun.user_message_id < current.user_message_id,
                AgentRun.knowledge_base_id != runtime.knowledge_base_id,
                AgentRun.status.in_(("completed", "partial_completed")),
            ).all()
            ids = {evidence_id for run in prior for evidence_id in (run.source_evidence_ids or [])}
            if ids:
                historical_titles = {row.title for row in db.query(AgentEvidence).filter(
                    AgentEvidence.id.in_(ids), AgentEvidence.user_id == runtime.user_id,
                ).all()}

    def distinctive(title: str) -> set[str]:
        return {token for token in NAME_TOKENS.findall(title.casefold().rsplit(".", 1)[0])
                if len(token) >= 3 and token not in GENERIC_NAME_TOKENS}

    matched_history = {title for title in historical_titles
                       if any(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", lower)
                              for token in distinctive(title))}
    titles = explicit_titles if explicit_titles else matched_history
    if len(titles) != 1:
        return False
    target = next(iter(titles))
    tokens = distinctive(target)
    if not tokens:
        return False

    # Do not infer absence from a fixed Top-K document page or from the model.
    current_titles: list[str] = []
    offset = 0
    while offset < 500:
        page = runtime.list_documents(offset=offset, limit=100)
        current_titles.extend(row["title"] for row in page["documents"])
        if not page["has_more"]:
            break
        offset = page["next_offset"]
    else:
        return False
    if any((title.casefold() == target.casefold() if explicit_titles
            else bool(tokens & distinctive(title))) for title in current_titles):
        return False

    absence_words = ("not included", "out of scope", "not present", "absent", "not available",
                     "不在", "未包含", "不存在", "未收录")
    for source in sources:
        quote = (source.get("quote") or "").casefold()
        for token in tokens:
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", quote):
                window = quote[max(0, match.start() - 120):match.end() + 120]
                if any(word in window for word in absence_words):
                    return False
    return True


def historical_citation_map(
    sessions: sessionmaker[Session], *, user_id: int, session_id: int,
    knowledge_base_id: int, current_run_id: str,
) -> dict[str, str]:
    """Use only prior final citations in this user's Thread and current KB.

    A stored label alone is not authorization. resolve_answer_citations repeats
    the current document/version/ownership check before accepting its evidence.
    """
    with sessions() as db:
        current = (db.query(AgentRun).filter_by(id=current_run_id, user_id=user_id,
                                                 session_id=session_id).one_or_none())
        if current is None or current.knowledge_base_id != knowledge_base_id:
            return {}
        previous = (db.query(AgentRun).filter(
            AgentRun.user_id == user_id, AgentRun.session_id == session_id,
            AgentRun.knowledge_base_id == knowledge_base_id,
            AgentRun.user_message_id < current.user_message_id,
            AgentRun.status.in_(("completed", "partial_completed")),
        ).order_by(AgentRun.user_message_id.desc()).all())
        result: dict[str, str] = {}
        for run in previous:
            if run.assistant_message_id is None:
                continue
            message = db.get(ChatMessage, run.assistant_message_id)
            if message is None or message.session_id != session_id or message.role != "assistant":
                continue
            for marker, evidence_id in (run.citation_refs or {}).items():
                if (LEGACY_SHORT_REF.fullmatch(marker) and marker in message.content
                        and evidence_id in (run.source_evidence_ids or [])):
                    result.setdefault(marker, evidence_id)
        return result


def resolve_answer_citations(
    answer: str,
    runtime: DocumentRuntime,
    *,
    require_citation: bool = True,
    target_document_ids: set[int] | None = None,
    historical_references: set[str] | None = None,
    historical_evidence: dict[str, str] | None = None,
) -> dict:
    """Resolve this invocation's visible labels without inventing or rewriting sources.

    Older UUID-based answers remain readable through validate_answer_citations and
    the evidence API. They are not accepted as evidence newly served this turn.
    """
    valid: list[dict] = []
    invalid: list[str] = []
    historical_refs: list[str] = []
    replacements: dict[str, str] = {}
    seen: set[str] = set()
    # Keep offsets while excluding Markdown code and link labels/destinations.
    visible = list(answer)
    for pattern in (r"(?ms)^\s*```[^\n]*\n.*?^\s*```[^\n]*$", r"`[^`\n]+`",
                    r"\[[^\]\n]+\]\([^\n)]*\)"):
        for hidden in re.finditer(pattern, answer):
            visible[hidden.start():hidden.end()] = " " * (hidden.end() - hidden.start())
    for match in CITATION_SHAPE.finditer("".join(visible)):
        marker = match.group(0)
        short = SHORT_REF.fullmatch(marker)
        legacy = LEGACY_SHORT_REF.fullmatch(marker)
        citation_like = (short is not None or legacy is not None
                         or re.fullmatch(r"\[-?[0-9]+\]|\[[a-zA-Z]{1,8}\]", marker) is not None
                         or "evidence:" in marker.lower())
        if not citation_like:
            continue
        if short is not None and re.search(r"^\s*$", answer[answer.rfind("\n", 0, match.start()) + 1:match.start()]) and re.match(r"\s+\S", answer[match.end():]):
            # A line-leading [1] label followed by prose is a list marker.
            continue
        if marker in seen:
            continue
        seen.add(marker)
        if legacy is not None:
            current_ref = runtime.legacy_citation_map.get(marker)
            if current_ref is None:
                invalid.append(marker)
                continue
            evidence_id = runtime.resolve_reference(current_ref)
            if evidence_id is None:
                invalid.append(marker)
                continue
            try:
                evidence = runtime.verify_evidence(evidence_id)
            except DocumentAccessError:
                invalid.append(marker)
            else:
                replacements[marker] = current_ref
                historical_refs.append(marker)
                valid.append({"citation_ref": current_ref, "evidence_id": evidence.id,
                              **asdict(evidence)})
            continue
        if short is None:
            invalid.append(marker)
            continue
        evidence_id = runtime.resolve_reference(marker)
        if evidence_id is None:
            invalid.append(marker)
            continue
        try:
            evidence = runtime.verify_evidence(evidence_id)
        except DocumentAccessError:
            invalid.append(marker)
            continue
        valid.append({"citation_ref": marker, "evidence_id": evidence_id, **asdict(evidence)})

    normalized_answer = answer
    for old_ref, current_ref in replacements.items():
        normalized_answer = normalized_answer.replace(old_ref, current_ref)
    valid = list({item["citation_ref"]: item for item in valid}.values())
    cited_ids = {item["document_id"] for item in valid}
    targets = set(target_document_ids or ())
    read_ids = runtime.read_document_ids & targets if targets else set(runtime.read_document_ids)
    coverage = {
        "target_document_ids": sorted(targets),
        "read_document_ids": sorted(read_ids),
        "cited_document_ids": sorted(cited_ids & targets if targets else cited_ids),
        "missing_read_document_ids": sorted(targets - read_ids),
        "missing_cited_document_ids": sorted(targets - cited_ids),
    }
    missing_citation = require_citation and not valid
    return {
        "answer_text": normalized_answer,
        "sources": valid,
        "valid": valid,
        "invalid": invalid,
        "historical_refs": historical_refs,
        "has_citations": bool(valid),
        "missing_citation": missing_citation,
        "comparison_coverage": coverage,
        "all_valid": not invalid and not missing_citation and not coverage["missing_read_document_ids"]
                     and not coverage["missing_cited_document_ids"],
        "semantic_support_checked": False,
    }


def validate_answer_citations(answer: str, runtime: DocumentRuntime,
                              *, require_citation: bool = False) -> dict:
    """Check current source identity and text; optionally reject uncited document answers."""
    valid = []
    invalid = []
    for evidence_id in dict.fromkeys(EVIDENCE_REF.findall(answer)):
        if not VALID_ID.fullmatch(evidence_id):
            invalid.append(evidence_id)
            continue
        try:
            valid.append(asdict(runtime.verify_evidence(evidence_id)))
        except DocumentAccessError:
            invalid.append(evidence_id)
    missing_citation = require_citation and not valid
    return {"valid": valid, "invalid": invalid,
            "has_citations": bool(valid),
            "missing_citation": missing_citation,
            "all_valid": not invalid and not missing_citation,
            "semantic_support_checked": False}
