"""seed the fixed 10-topic taxonomy

Revision ID: 0004_seed_topics
Revises: 0003_vector_index
Create Date: 2026-06-10

Section 5.9: reference data the application logic depends on belongs in a
migration, not a seed script. Idempotent upsert on the natural key topics.slug.
"""

from collections.abc import Sequence

from sqlalchemy import bindparam, table
from sqlalchemy import column as sa_column
from sqlalchemy.dialects.postgresql import insert as pg_insert

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_seed_topics"
down_revision: str | None = "0003_vector_index"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Section 5.9 — fixed topic taxonomy (name, slug).
TOPICS: list[dict[str, str]] = [
    {"name": "AI", "slug": "ai"},
    {"name": "Lending", "slug": "lending"},
    {"name": "Payments", "slug": "payments"},
    {"name": "Embedded Finance", "slug": "embedded-finance"},
    {"name": "Partnerships", "slug": "partnerships"},
    {"name": "Regulation", "slug": "regulation"},
    {"name": "Fraud Detection", "slug": "fraud-detection"},
    {"name": "Digital Banking", "slug": "digital-banking"},
    {"name": "Crypto", "slug": "crypto"},
    {"name": "BaaS", "slug": "baas"},
]


def upgrade() -> None:
    topics = table(
        "topics",
        sa_column("name"),
        sa_column("slug"),
    )
    stmt = pg_insert(topics).values(
        name=bindparam("name"),
        slug=bindparam("slug"),
    )
    # Idempotent: re-running the migration (or seeding) never duplicates rows.
    stmt = stmt.on_conflict_do_update(
        index_elements=["slug"],
        set_={"name": stmt.excluded.name},
    )
    op.get_bind().execute(stmt, TOPICS)


def downgrade() -> None:
    slugs = [t["slug"] for t in TOPICS]
    topics = table("topics", sa_column("slug"))
    op.execute(
        topics.delete().where(topics.c.slug.in_(slugs))
    )
