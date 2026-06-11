"""one running ingestion_run per source (active-run guard, P2.8)

Revision ID: 0005_one_running_run_per_source
Revises: 0004_seed_topics
Create Date: 2026-06-11

§7.8.1: ``POST /api/v1/admin/ingestion/runs`` may not start a second run for a
source while one is already ``running`` (it returns ``409 DUPLICATE_RESOURCE``).
The admin endpoint checks for an active run and inserts the new ``running`` row in
one transaction, but a SELECT-then-INSERT alone is not race-safe under two
concurrent triggers. This partial unique index makes the guard atomic at the
database level: at most one row per ``source_id`` can have ``status = 'running'``,
so a racing second INSERT trips the constraint and the endpoint converts the
``IntegrityError`` into the same 409. Terminal rows (``completed`` / ``failed``)
are unconstrained, so a source accumulates unlimited run history.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_one_running_run_per_source"
down_revision: str | None = "0004_seed_topics"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX_NAME = "uq_ingestion_runs_one_running_per_source"


def upgrade() -> None:
    op.execute(
        f"""
        CREATE UNIQUE INDEX {_INDEX_NAME}
          ON ingestion_runs (source_id)
          WHERE status = 'running'
        """
    )


def downgrade() -> None:
    op.execute(f"DROP INDEX IF EXISTS {_INDEX_NAME}")
