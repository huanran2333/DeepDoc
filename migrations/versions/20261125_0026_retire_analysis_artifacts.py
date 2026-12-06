"""Retire the standalone artifact store; final Run results remain intact.

Revision ID: 20261125_0026
Revises: 20261124_0025
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261125_0026"
down_revision = "20261124_0025"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index("ix_analysis_artifacts_user_created", table_name="analysis_artifacts")
    op.drop_table("analysis_artifacts")


def downgrade() -> None:
    # Recreates only the schema. Rows deleted by the upgrade cannot be restored by Alembic.
    op.create_table(
        "analysis_artifacts",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("knowledge_base_id", sa.Integer(), nullable=False),
        sa.Column("origin_run_id", sa.String(36), nullable=False),
        sa.Column("origin_session_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(24), nullable=False),
        sa.Column("title", sa.String(160), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("structured_data", JSONB(), nullable=True),
        sa.Column("citation_refs_snapshot", JSONB(), nullable=False),
        sa.Column("source_snapshot", JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("kind IN ('answer', 'summary', 'extraction', 'comparison', 'analysis')",
                           name="analysis_artifact_kind_check"),
        sa.UniqueConstraint("user_id", "origin_run_id", name="uq_analysis_artifacts_user_run"),
    )
    op.create_index("ix_analysis_artifacts_user_created", "analysis_artifacts", ["user_id", "created_at", "id"])
