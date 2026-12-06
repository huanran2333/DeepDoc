"""Basic authenticated management of the user's native Deep Agents memory files."""

from typing import Annotated

from fastapi import APIRouter, Depends
from app.agent.persistence import clear_user_memories, list_user_memories, persistence_connections
from app.auth.dependencies import get_current_user
from app.db.models import User

router = APIRouter(prefix="/memories", tags=["memories"])


@router.get("")
def get_memories(current_user: Annotated[User, Depends(get_current_user)]) -> dict:
    with persistence_connections() as (_checkpointer, store):
        return {"files": list_user_memories(store, current_user.id)}


@router.delete("")
def delete_memories(current_user: Annotated[User, Depends(get_current_user)]) -> dict:
    with persistence_connections() as (_checkpointer, store):
        return {"deleted": clear_user_memories(store, current_user.id)}
