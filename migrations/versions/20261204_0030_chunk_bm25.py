"""Add transactionally maintained BM25 postings for document chunks.

Revision ID: 20261204_0030
Revises: 20261203_0029
"""
from collections import Counter

from alembic import op
import sqlalchemy as sa

from app.lexical_index import TOKENIZER_VERSION, tokenize_v1

revision = "20261204_0030"
down_revision = "20261203_0029"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chunk_search_index",
        sa.Column("chunk_id", sa.Integer(), sa.ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("tokenizer_version", sa.String(64), nullable=False),
        sa.CheckConstraint("token_count >= 0", name="ck_chunk_search_token_count"),
    )
    op.create_table(
        "chunk_search_terms",
        sa.Column("chunk_id", sa.Integer(), sa.ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("token", sa.String(128), primary_key=True),
        sa.Column("frequency", sa.Integer(), nullable=False),
        sa.CheckConstraint("frequency > 0", name="ck_chunk_search_frequency"),
    )
    op.create_index("ix_chunk_search_terms_token", "chunk_search_terms", ["token"])
    connection = op.get_bind()
    last_id = 0
    while rows := connection.execute(
        sa.text("SELECT id, chunk_text FROM chunks WHERE id > :last_id ORDER BY id LIMIT 100"),
        {"last_id": last_id},
    ).all():
        indexes, terms = [], []
        for chunk_id, body in rows:
            counts = Counter(tokenize_v1(body))
            indexes.append({"chunk_id": chunk_id, "token_count": sum(counts.values()),
                            "tokenizer_version": TOKENIZER_VERSION})
            terms.extend({"chunk_id": chunk_id, "token": term, "frequency": count}
                         for term, count in counts.items())
        connection.execute(sa.text("INSERT INTO chunk_search_index (chunk_id, token_count, tokenizer_version) "
                                   "VALUES (:chunk_id, :token_count, :tokenizer_version)"), indexes)
        if terms:
            connection.execute(sa.text("INSERT INTO chunk_search_terms (chunk_id, token, frequency) "
                                       "VALUES (:chunk_id, :token, :frequency)"), terms)
        last_id = rows[-1][0]


def downgrade() -> None:
    op.drop_index("ix_chunk_search_terms_token", table_name="chunk_search_terms")
    op.drop_table("chunk_search_terms")
    op.drop_table("chunk_search_index")
