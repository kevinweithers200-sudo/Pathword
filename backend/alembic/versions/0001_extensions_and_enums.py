"""extensions, enums, and helper functions

Revision ID: 0001_extensions_and_enums
Revises:
Create Date: 2026-06-10

Per Section 5.8 migration plan:
- CREATE EXTENSION vector, citext
- all 12 CREATE TYPE enums (5.2)
- set_updated_at() and the mutation-rejecting functions (5.1, 5.3, 13.4)
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001_extensions_and_enums"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# (enum type name, ordered values) per Section 5.2.
ENUMS: list[tuple[str, list[str]]] = [
    (
        "doc_type",
        [
            "press_release",
            "news_article",
            "regulatory_announcement",
            "earnings_call",
            "product_launch",
        ],
    ),
    ("document_status", ["pending", "processing", "processed", "failed"]),
    (
        "event_type",
        [
            "product_launch",
            "acquisition",
            "partnership",
            "charter_approval",
            "ai_announcement",
            "funding",
            "regulatory_action",
            "executive_change",
            "market_entry",
        ],
    ),
    ("user_role", ["admin", "analyst", "product_manager", "executive"]),
    ("alert_status", ["open", "acknowledged", "resolved"]),
    ("severity_level", ["low", "medium", "high", "critical"]),
    ("trend_status", ["emerging", "active", "fading"]),
    (
        "insight_type",
        ["impact_assessment", "opportunity", "threat", "recommendation"],
    ),
    (
        "entity_type",
        [
            "company",
            "person",
            "product",
            "technology",
            "regulator",
            "financial_metric",
            "location",
        ],
    ),
    ("source_type", ["mock", "rss", "web_scrape", "api"]),
    ("run_status", ["running", "completed", "failed"]),
    ("chat_role", ["user", "assistant", "system"]),
]


def upgrade() -> None:
    # 5.1 — extensions.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS citext")

    # 5.2 — enum types.
    for name, values in ENUMS:
        rendered = ", ".join(f"'{v}'" for v in values)
        op.execute(f"CREATE TYPE {name} AS ENUM ({rendered})")

    # 5.1 — shared updated_at trigger function.
    op.execute(
        """
        CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
        BEGIN
          NEW.updated_at = now();
          RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )

    # 5.3 — documents immutability guard (raw_text / content_hash).
    op.execute(
        """
        CREATE OR REPLACE FUNCTION reject_mutation() RETURNS trigger AS $$
        BEGIN
          RAISE EXCEPTION 'documents.raw_text and documents.content_hash are immutable after ingest; re-ingest to create a new version';
        END;
        $$ LANGUAGE plpgsql;
        """
    )

    # 13.4 — audit_log append-only guard (separate function so the documents
    # message above is preserved; both functions simply reject the mutation).
    op.execute(
        """
        CREATE OR REPLACE FUNCTION reject_audit_mutation() RETURNS trigger AS $$
        BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END;
        $$ LANGUAGE plpgsql;
        """
    )


def downgrade() -> None:
    op.execute("DROP FUNCTION IF EXISTS reject_audit_mutation()")
    op.execute("DROP FUNCTION IF EXISTS reject_mutation()")
    op.execute("DROP FUNCTION IF EXISTS set_updated_at()")

    for name, _ in reversed(ENUMS):
        op.execute(f"DROP TYPE IF EXISTS {name}")

    op.execute("DROP EXTENSION IF EXISTS citext")
    op.execute("DROP EXTENSION IF EXISTS vector")
