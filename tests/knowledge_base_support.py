"""Create a default KB for legacy tests that seed users directly via ORM."""

from app.db.models import KnowledgeBase
from app.db.session import SessionLocal


def default_kb_id(user_id: int) -> int:
    with SessionLocal() as session:
        knowledge_base = session.query(KnowledgeBase).filter_by(user_id=user_id, is_default=True).one_or_none()
        if knowledge_base is None:
            knowledge_base = KnowledgeBase(user_id=user_id, name="Default", is_default=True)
            session.add(knowledge_base)
            session.commit()
        return knowledge_base.id
