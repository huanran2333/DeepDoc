"""Keep verified source IDs with completed Runs for later authorized display.

Revision ID: 20261120_0018
Revises: 20261120_0017
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261120_0018"
down_revision = "20261120_0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column(
        "source_evidence_ids", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb"),
    ))


def downgrade() -> None:
    op.drop_column("agent_runs", "source_evidence_ids")
