"""Remove batch history when its otherwise deletable knowledge base is deleted.

Revision ID: 20261123_0022
Revises: 20261123_0021
"""

from alembic import op

revision = "20261123_0022"
down_revision = "20261123_0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("fk_document_batch_knowledge_base_owner", "document_batches", type_="foreignkey")
    op.create_foreign_key(
        "fk_document_batch_knowledge_base_owner", "document_batches", "knowledge_bases",
        ["knowledge_base_id", "user_id"], ["id", "user_id"], ondelete="CASCADE",
    )


def downgrade() -> None:
    op.drop_constraint("fk_document_batch_knowledge_base_owner", "document_batches", type_="foreignkey")
    op.create_foreign_key(
        "fk_document_batch_knowledge_base_owner", "document_batches", "knowledge_bases",
        ["knowledge_base_id", "user_id"], ["id", "user_id"],
    )
