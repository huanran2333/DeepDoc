"""Keep extracted versions and nullable legacy-safe chunk positions."""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "20261118_0014"
down_revision: Union[str, Sequence[str], None] = "20261118_0013"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("content_version", sa.Integer(), nullable=False, server_default="1"))
    op.create_table(
        "document_content_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=True),
        sa.Column("source_units", JSONB(), nullable=True),
        sa.Column("parser_version", sa.String(80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("document_id", "version", name="uq_document_content_version"),
    )
    op.create_index("ix_document_content_versions_document_id", "document_content_versions", ["document_id"])
    op.execute("""
        INSERT INTO document_content_versions (document_id, version, extracted_text, source_units, parser_version)
        SELECT id, 1, extracted_text, NULL, 'legacy-unknown' FROM documents
    """)
    op.add_column("chunks", sa.Column("content_version", sa.Integer(), nullable=False, server_default="1"))
    op.add_column("chunks", sa.Column("start_char", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("end_char", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("start_page", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("end_page", sa.Integer(), nullable=True))
    op.drop_constraint("uq_chunks_document_order", "chunks", type_="unique")
    op.create_unique_constraint("uq_chunks_document_version_order", "chunks", ["document_id", "content_version", "chunk_order"])


def downgrade() -> None:
    bind = op.get_bind()
    if bind.execute(sa.text("""
        SELECT EXISTS (SELECT 1 FROM documents WHERE content_version <> 1)
            OR EXISTS (SELECT 1 FROM document_content_versions WHERE version <> 1)
            OR EXISTS (SELECT 1 FROM chunks WHERE content_version <> 1)
    """)).scalar():
        raise RuntimeError("Cannot downgrade after additional content versions: would invalidate historical content")
    op.drop_constraint("uq_chunks_document_version_order", "chunks", type_="unique")
    op.create_unique_constraint("uq_chunks_document_order", "chunks", ["document_id", "chunk_order"])
    for column in ("end_page", "start_page", "end_char", "start_char", "content_version"):
        op.drop_column("chunks", column)
    op.drop_index("ix_document_content_versions_document_id", table_name="document_content_versions")
    op.drop_table("document_content_versions")
    op.drop_column("documents", "content_version")
