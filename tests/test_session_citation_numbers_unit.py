"""Citation parsing checks that need no database or model service."""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.agent.citations import resolve_answer_citations
from app.agent.execution import StreamRecorder
from app.agent.runtime import DocumentAccessError, DocumentRuntime, Evidence
from app.agent.session_aliases import register
from app.db.base import Base
from app.db.models import AgentEvidenceAlias, ChatSession, User


class Runtime:
    def __init__(self):
        self.aliases = {"[2]": "evidence-b", "[5]": "evidence-e"}
        self.legacy_citation_map = {"[aaaaaaaaaaaaaaaa:1]": "[2]"}
        self.read_document_ids = set()

    def resolve_reference(self, marker):
        return self.aliases.get(marker)

    def verify_evidence(self, evidence_id):
        if evidence_id == "evidence-e":
            raise DocumentAccessError("Evidence is outside the current scope")
        return Evidence(evidence_id, 1, 1, "document", "source", 0, 6, None, None)


def test_session_numbers_are_preserved_without_renumbering():
    checked = resolve_answer_citations("Fact [2]", Runtime())
    assert checked["all_valid"]
    assert checked["answer_text"] == "Fact [2]"
    assert [source["citation_ref"] for source in checked["sources"]] == ["[2]"]


def test_unknown_invalid_and_stale_numbers_are_rejected():
    for marker in ("[99]", "[0]", "[-1]", "[01]", "[abc]", "[5]"):
        checked = resolve_answer_citations(f"Fact {marker}", Runtime())
        assert not checked["all_valid"], marker
        assert marker in checked["invalid"], marker


def test_code_links_and_list_labels_are_not_citations():
    answer = "```text\n[2]\n```\n`[2]`\n[2](https://example.test)\n[2] item"
    checked = resolve_answer_citations(answer, Runtime(), require_citation=False)
    assert checked["sources"] == []
    assert checked["invalid"] == []


def test_legacy_final_marker_uses_only_trusted_mapping():
    checked = resolve_answer_citations("Fact [aaaaaaaaaaaaaaaa:1]", Runtime())
    assert checked["all_valid"]
    assert checked["answer_text"] == "Fact [2]"
    assert checked["historical_refs"] == ["[aaaaaaaaaaaaaaaa:1]"]


def test_unmapped_legacy_marker_cannot_be_guessed():
    checked = resolve_answer_citations("Fact [bbbbbbbbbbbbbbbb:1]", Runtime())
    assert checked["invalid"] == ["[bbbbbbbbbbbbbbbb:1]"]


def test_verified_final_is_streamed_when_draft_was_held_or_absent():
    events = []
    recorder = StreamRecorder(lambda kind, payload: events.append((kind, payload)),
                              hold_text_until_verified=True)
    recorder.add_text("Old [aaaaaaaaaaaaaaaa:1]")
    assert events == []
    recorder.publish_verified_final("New [2]")
    assert events == [("text_delta", {"text": "New [2]"})]
    events.clear()
    StreamRecorder(lambda kind, payload: events.append((kind, payload))).publish_verified_final("Fact [2]")
    assert events == [("text_delta", {"text": "Fact [2]"})]


def test_aliases_persist_across_sessions_and_never_rebind_numbers():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[User.__table__, ChatSession.__table__,
                                              AgentEvidenceAlias.__table__])
    with Session(engine) as db:
        user = User(email="alias@example.test")
        db.add(user)
        db.flush()
        first = ChatSession(user_id=user.id)
        second = ChatSession(user_id=user.id)
        db.add_all((first, second))
        db.flush()
        user_id, first_id, second_id = user.id, first.id, second.id
        assert register(db, session_id=first_id, user_id=user_id, evidence_id="evidence-a") == 1
        assert register(db, session_id=first_id, user_id=user_id, evidence_id="evidence-b") == 2
        db.commit()
    with Session(engine) as db:
        assert register(db, session_id=first_id, user_id=user_id, evidence_id="evidence-a") == 1
        assert register(db, session_id=first_id, user_id=user_id, evidence_id="evidence-c") == 3
        assert register(db, session_id=second_id, user_id=user_id, evidence_id="evidence-c") == 1
        db.commit()
    with Session(engine) as db:
        assert [(row.citation_no, row.evidence_id) for row in db.query(AgentEvidenceAlias)
                .filter_by(session_id=first_id).order_by(AgentEvidenceAlias.citation_no)] == [
                    (1, "evidence-a"), (2, "evidence-b"), (3, "evidence-c")]
    reopened = DocumentRuntime(sessionmaker(bind=engine), user_id, 1, session_id=first_id)
    other = DocumentRuntime(sessionmaker(bind=engine), user_id, 1, session_id=second_id)
    assert reopened.resolve_reference("[3]") == "evidence-c"
    assert reopened.resolve_reference("[99]") is None
    assert other.resolve_reference("[1]") == "evidence-c"
    assert other.resolve_reference("[2]") is None
    engine.dispose()
