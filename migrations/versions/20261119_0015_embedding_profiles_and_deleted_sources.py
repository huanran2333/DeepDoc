"""Retain unknown legacy vectors while tagging new embeddings and deleted sources."""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "20261119_0015"
down_revision: Union[str, Sequence[str], None] = "20261118_0014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # PostgreSQL pgvector permits vector(n) -> vector without rewriting old values.
    op.alter_column("chunks", "embedding", type_=Vector(), existing_type=Vector(1024), existing_nullable=True)
    op.add_column("chunks", sa.Column("embedding_profile", sa.String(128), nullable=True))
    op.add_column("chunks", sa.Column("embedding_dimension", sa.Integer(), nullable=True))
    op.create_check_constraint(
        "ck_chunks_embedding_profile_complete", "chunks",
        "(embedding_profile IS NULL AND embedding_dimension IS NULL) OR "
        "(embedding_profile IS NOT NULL AND embedding_dimension > 0)",
    )
    op.create_index("ix_chunks_embedding_profile", "chunks", ["embedding_profile"])
    op.add_column("query_sources", sa.Column("source_deleted", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.execute("""
        UPDATE query_sources AS source SET source_deleted = true
        WHERE NOT EXISTS (SELECT 1 FROM documents WHERE documents.id = source.document_id)
    """)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.execute(sa.text("SELECT EXISTS (SELECT 1 FROM chunks WHERE embedding IS NOT NULL AND vector_dims(embedding) <> 1024)")).scalar():
        raise RuntimeError("Cannot downgrade: non-1024-dimensional embeddings would be lost")
    op.drop_column("query_sources", "source_deleted")
    op.drop_index("ix_chunks_embedding_profile", table_name="chunks")
    op.drop_constraint("ck_chunks_embedding_profile_complete", "chunks", type_="check")
    op.drop_column("chunks", "embedding_dimension")
    op.drop_column("chunks", "embedding_profile")
    op.alter_column("chunks", "embedding", type_=Vector(1024), existing_type=Vector(), existing_nullable=True)
