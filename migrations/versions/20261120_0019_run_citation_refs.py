"""Persist verified final citation marker to evidence ID mapping.

Revision ID: 20261120_0019
Revises: 20261120_0018
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261120_0019"
down_revision = "20261120_0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column(
        "citation_refs", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb"),
    ))


def downgrade() -> None:
    op.drop_column("agent_runs", "citation_refs")
