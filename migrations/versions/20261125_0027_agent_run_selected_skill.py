"""Persist an optional built-in Skill choice on each Agent Run.

Revision ID: 20261125_0027
Revises: 20261125_0026
"""

from alembic import op
import sqlalchemy as sa

revision = "20261125_0027"
down_revision = "20261125_0026"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column("selected_skill", sa.String(length=64), nullable=True))
    op.create_check_constraint(
        "agent_run_selected_skill_check", "agent_runs",
        "selected_skill IS NULL OR selected_skill IN ('document-summary', 'information-extraction', 'document-comparison', 'comprehensive-analysis')",
    )


def downgrade() -> None:
    op.drop_constraint("agent_run_selected_skill_check", "agent_runs", type_="check")
    op.drop_column("agent_runs", "selected_skill")
