"""User-owned knowledge base management; current selection remains client state."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.db.models import AgentRun, Document, KnowledgeBase, User
from app.db.session import get_db

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge-bases"])


class KnowledgeBaseInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class KnowledgeBaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    is_default: bool


def owned_knowledge_base(session: Session, user_id: int, knowledge_base_id: int) -> KnowledgeBase:
    knowledge_base = session.query(KnowledgeBase).filter_by(id=knowledge_base_id, user_id=user_id).one_or_none()
    if knowledge_base is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    return knowledge_base


def default_knowledge_base(session: Session, user_id: int) -> KnowledgeBase:
    knowledge_base = session.query(KnowledgeBase).filter_by(user_id=user_id, is_default=True).one_or_none()
    if knowledge_base is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Default knowledge base is missing")
    return knowledge_base


@router.get("", response_model=list[KnowledgeBaseResponse])
def list_knowledge_bases(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> list[KnowledgeBase]:
    return session.query(KnowledgeBase).filter_by(user_id=current_user.id).order_by(KnowledgeBase.id).all()


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
def create_knowledge_base(
    request: KnowledgeBaseInput,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> KnowledgeBase:
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Knowledge base name is required")
    knowledge_base = KnowledgeBase(user_id=current_user.id, name=name, is_default=False)
    session.add(knowledge_base)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=409, detail="Knowledge base name already exists") from None
    session.refresh(knowledge_base)
    return knowledge_base


@router.get("/{knowledge_base_id}", response_model=KnowledgeBaseResponse)
def get_knowledge_base(
    knowledge_base_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> KnowledgeBase:
    return owned_knowledge_base(session, current_user.id, knowledge_base_id)


@router.patch("/{knowledge_base_id}", response_model=KnowledgeBaseResponse)
def rename_knowledge_base(
    knowledge_base_id: int,
    request: KnowledgeBaseInput,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> KnowledgeBase:
    knowledge_base = owned_knowledge_base(session, current_user.id, knowledge_base_id)
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Knowledge base name is required")
    knowledge_base.name = name
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=409, detail="Knowledge base name already exists") from None
    session.refresh(knowledge_base)
    return knowledge_base


@router.delete("/{knowledge_base_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_knowledge_base(
    knowledge_base_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> None:
    knowledge_base = owned_knowledge_base(session, current_user.id, knowledge_base_id)
    if (knowledge_base.is_default
            or session.query(Document).filter_by(knowledge_base_id=knowledge_base.id).first() is not None
            or session.query(AgentRun).filter_by(knowledge_base_id=knowledge_base.id).first() is not None):
        raise HTTPException(status_code=409, detail="Default or nonempty knowledge base cannot be deleted")
    session.delete(knowledge_base)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=409, detail="Knowledge base is in use") from None
