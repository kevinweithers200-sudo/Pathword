"""HNSW vector index on document_chunks.embedding

Revision ID: 0003_vector_index
Revises: 0002_core_tables
Create Date: 2026-06-10

Section 5.5 / 5.8: HNSW index with vector_cosine_ops, m=16, ef_construction=64,
created inside an autocommit block so future environments can switch to
CONCURRENTLY without restructuring this migration.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_vector_index"
down_revision: str | None = "0002_core_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(
            """
            CREATE INDEX ix_document_chunks_embedding
              ON document_chunks
              USING hnsw (embedding vector_cosine_ops)
              WITH (m = 16, ef_construction = 64)
            """
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding")
