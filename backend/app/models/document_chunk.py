"""``document_chunks`` table (Section 5.3, Document pipeline tables).

The HNSW index on ``embedding`` is created by migration 0003. The ``tsv`` column
is a Postgres ``GENERATED ALWAYS ... STORED`` column (5.7) and its GIN index is
created in migration 0002.
"""

from __future__ import annotations

import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Computed,
    ForeignKey,
    Index,
    Integer,
    UniqueConstraint,
)
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, uuid_pk


class DocumentChunk(TimestampMixin, Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_id_chunk_index",
        ),
        CheckConstraint("token_count > 0", name="ck_document_chunks_token_count"),
        # GIN index on the generated tsv column (5.4).
        Index("ix_document_chunks_tsv", "tsv", postgresql_using="gin"),
        # HNSW vector index (5.5). Declared here for metadata parity / alembic
        # check only — physical creation happens in migration 0003's autocommit
        # block.  ``Base.metadata.create_all()`` is NOT a supported bootstrap
        # path; attempting it will fail because HNSW requires SET
        # maintenance_work_mem and a transaction-less CREATE INDEX.
        Index(
            "ix_document_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": "16", "ef_construction": "64"},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    # Embedding model + dims are pinned in app/llm/models.py (the registry is the
    # single source of truth for model names); NULL until the embed node runs.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(1536), nullable=True)
    # GENERATED ALWAYS AS (to_tsvector('english', text)) STORED.
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', text)", persisted=True),
        nullable=True,
    )
    section_path: Mapped[str] = mapped_column(nullable=False, server_default=sa_text("''"))
