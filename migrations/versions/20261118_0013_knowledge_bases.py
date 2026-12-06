"""Create user-owned knowledge bases and assign existing documents."""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261118_0013"
down_revision: Union[str, Sequence[str], None] = "20260901_0012"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "knowledge_bases",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("user_id", "name", name="uq_knowledge_bases_user_name"),
        sa.UniqueConstraint("id", "user_id", name="uq_knowledge_bases_id_user"),
    )
    op.create_index("ix_knowledge_bases_user_id", "knowledge_bases", ["user_id"])
    op.execute("INSERT INTO knowledge_bases (user_id, name, is_default) SELECT id, 'Default', true FROM users")
    op.add_column("documents", sa.Column("knowledge_base_id", sa.Integer(), nullable=True))
    op.execute("UPDATE documents AS d SET knowledge_base_id = kb.id FROM knowledge_bases AS kb WHERE d.user_id = kb.user_id AND kb.is_default = true")
    op.alter_column("documents", "knowledge_base_id", nullable=False)
    op.create_index("ix_documents_knowledge_base_id", "documents", ["knowledge_base_id"])
    op.create_foreign_key(
        "fk_documents_knowledge_base_owner", "documents", "knowledge_bases",
        ["knowledge_base_id", "user_id"], ["id", "user_id"],
    )


def downgrade() -> None:
    op.drop_constraint("fk_documents_knowledge_base_owner", "documents", type_="foreignkey")
    op.drop_index("ix_documents_knowledge_base_id", table_name="documents")
    op.drop_column("documents", "knowledge_base_id")
    op.drop_index("ix_knowledge_bases_user_id", table_name="knowledge_bases")
    op.drop_table("knowledge_bases")
