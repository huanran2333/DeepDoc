"""Add user-owned display names, categories and tags without rewriting document bodies.

Revision ID: 20261125_0028
Revises: 20261125_0027
"""

from alembic import op
import sqlalchemy as sa

revision = "20261125_0028"
down_revision = "20261125_0027"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_categories",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.UniqueConstraint("user_id", "name", name="uq_document_category_user_name"),
        sa.UniqueConstraint("id", "user_id", name="uq_document_category_id_user"),
    )
    op.create_index("ix_document_categories_user_id", "document_categories", ["user_id"])
    op.create_table(
        "document_tags",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.UniqueConstraint("user_id", "name", name="uq_document_tag_user_name"),
        sa.UniqueConstraint("id", "user_id", name="uq_document_tag_id_user"),
    )
    op.create_index("ix_document_tags_user_id", "document_tags", ["user_id"])
    op.add_column("documents", sa.Column("display_name", sa.String(255), nullable=True))
    op.add_column("documents", sa.Column("category_id", sa.Integer(), nullable=True))
    op.create_unique_constraint("uq_documents_id_user", "documents", ["id", "user_id"])
    op.create_foreign_key(
        "fk_documents_category_owner", "documents", "document_categories",
        ["category_id", "user_id"], ["id", "user_id"], deferrable=True, initially="DEFERRED",
    )
    op.create_index("ix_documents_category_id", "documents", ["category_id"])
    op.create_table(
        "document_tag_links",
        sa.Column("document_id", sa.Integer(), primary_key=True),
        sa.Column("tag_id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["document_id", "user_id"], ["documents.id", "documents.user_id"],
                                name="fk_document_tag_link_document_owner", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["tag_id", "user_id"], ["document_tags.id", "document_tags.user_id"],
                                name="fk_document_tag_link_tag_owner", ondelete="CASCADE"),
    )
    op.create_index("ix_document_tag_links_tag_id", "document_tag_links", ["tag_id"])


def downgrade() -> None:
    op.drop_table("document_tag_links")
    op.drop_index("ix_documents_category_id", table_name="documents")
    op.drop_constraint("fk_documents_category_owner", "documents", type_="foreignkey")
    op.drop_constraint("uq_documents_id_user", "documents", type_="unique")
    op.drop_column("documents", "category_id")
    op.drop_column("documents", "display_name")
    op.drop_table("document_tags")
    op.drop_table("document_categories")
