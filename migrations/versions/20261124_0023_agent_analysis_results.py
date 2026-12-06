"""Keep an optional Run document scope and one verified analysis result package.

Revision ID: 20261124_0023
Revises: 20261123_0022
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261124_0023"
down_revision = "20261123_0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column("selected_document_ids", JSONB(), nullable=True))
    op.add_column("agent_runs", sa.Column("selected_document_versions", JSONB(), nullable=True))
    op.add_column("agent_runs", sa.Column("result_kind", sa.String(24), nullable=False,
                                           server_default="answer"))
    op.add_column("agent_runs", sa.Column("result_data", JSONB(), nullable=True))
    op.create_check_constraint("agent_run_result_kind_check", "agent_runs",
        "result_kind IN ('answer', 'summary', 'extraction', 'comparison', 'analysis')")


def downgrade() -> None:
    op.drop_constraint("agent_run_result_kind_check", "agent_runs", type_="check")
    op.drop_column("agent_runs", "result_data")
    op.drop_column("agent_runs", "result_kind")
    op.drop_column("agent_runs", "selected_document_versions")
    op.drop_column("agent_runs", "selected_document_ids")
