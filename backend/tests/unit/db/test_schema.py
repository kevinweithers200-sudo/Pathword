"""Schema-reflection guard for the migrated test database (Phase 1 risk table).

Reflects the live ``pathword_test`` schema (built by ``alembic upgrade head``)
and asserts the two non-default ``document_chunks`` indexes exist with the
correct access methods:

- ``ix_document_chunks_embedding`` — HNSW (pgvector), created in migration 0003.
- ``ix_document_chunks_tsv`` — GIN over the generated ``tsv`` column (0002).

These are created via raw SQL in the migrations (HNSW needs an autocommit /
``maintenance_work_mem`` block, and the GIN index targets a GENERATED column),
so this test catches any regression where a migration stops emitting them.
Queries the ``pg_indexes`` catalog through the per-test connection.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection


async def _index_def(conn: AsyncConnection, indexname: str) -> str | None:
    """Return the ``indexdef`` for ``indexname`` from ``pg_indexes`` (or None)."""
    result = await conn.execute(
        text(
            "SELECT indexdef FROM pg_indexes "
            "WHERE schemaname = 'public' "
            "AND tablename = 'document_chunks' "
            "AND indexname = :name"
        ),
        {"name": indexname},
    )
    return result.scalar_one_or_none()


async def test_embedding_index_is_hnsw(db_connection: AsyncConnection) -> None:
    indexdef = await _index_def(db_connection, "ix_document_chunks_embedding")
    assert indexdef is not None, "ix_document_chunks_embedding is missing"
    # pg_indexes renders the access method as "USING hnsw".
    assert "USING hnsw" in indexdef, indexdef
    assert "vector_cosine_ops" in indexdef, indexdef


async def test_tsv_index_is_gin(db_connection: AsyncConnection) -> None:
    indexdef = await _index_def(db_connection, "ix_document_chunks_tsv")
    assert indexdef is not None, "ix_document_chunks_tsv is missing"
    assert "USING gin" in indexdef, indexdef


async def test_document_chunks_indexes_present(db_connection: AsyncConnection) -> None:
    """Both required indexes show up in a single catalog scan."""
    result = await db_connection.execute(
        text(
            "SELECT indexname FROM pg_indexes "
            "WHERE schemaname = 'public' AND tablename = 'document_chunks'"
        )
    )
    names = {row[0] for row in result}
    assert "ix_document_chunks_embedding" in names
    assert "ix_document_chunks_tsv" in names
