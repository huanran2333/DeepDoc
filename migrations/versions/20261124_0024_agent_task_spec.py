"""Keep optional legacy task specifications readable on Agent Runs.

Revision ID: 20261124_0024
Revises: 20261124_0023
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261124_0024"
down_revision = "20261124_0023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column("task_spec", JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("agent_runs", "task_spec")
