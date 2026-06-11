"""core tables, triggers, and indexes

Revision ID: 0002_core_tables
Revises: 0001_extensions_and_enums
Create Date: 2026-06-10

All 21 tables from Section 5.3 (verbatim DDL), the per-table updated_at
triggers (5.1), the documents_immutable_content trigger (5.3) and
audit_log_append_only trigger (13.4), and every btree/GIN index from 5.4
(including the generated tsv column's GIN index). The HNSW embedding index is
deferred to revision 0003 (autocommit block).
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_core_tables"
down_revision: str | None = "0001_extensions_and_enums"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Tables that carry created_at/updated_at and therefore get a set_updated_at
# trigger (5.1). chat_messages, citations, ingestion_runs, llm_calls, audit_log
# all carry /* ts */ in 5.3, so every one of the 21 tables is included.
UPDATED_AT_TABLES = [
    "users",
    "competitors",
    "sources",
    "topics",
    "documents",
    "document_chunks",
    "extracted_entities",
    "document_topics",
    "events",
    "trends",
    "trend_documents",
    "insights",
    "alert_rules",
    "alerts",
    "briefings",
    "chat_sessions",
    "chat_messages",
    "citations",
    "ingestion_runs",
    "llm_calls",
    "audit_log",
]

# Tables in creation order (FK dependency order) for clean downgrade reversal.
TABLES_IN_ORDER = [
    "users",
    "competitors",
    "sources",
    "topics",
    "documents",
    "document_chunks",
    "extracted_entities",
    "document_topics",
    "events",
    "trends",
    "trend_documents",
    "insights",
    "alert_rules",
    "alerts",
    "briefings",
    "chat_sessions",
    "chat_messages",
    "citations",
    "ingestion_runs",
    "llm_calls",
    "audit_log",
]


DDL = r"""
-- ============================ Identity and reference ============================
CREATE TABLE users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email citext NOT NULL,
    password_hash text NOT NULL,
    full_name text NOT NULL,
    role user_role NOT NULL DEFAULT 'analyst',
    is_active boolean NOT NULL DEFAULT true,
    last_login_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_users_email UNIQUE (email)
);

CREATE TABLE competitors (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    slug text NOT NULL,
    website_url text,
    description text NOT NULL DEFAULT '',
    ticker text,
    aliases text[] NOT NULL DEFAULT '{}',
    is_tracked boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_competitors_name UNIQUE (name),
    CONSTRAINT uq_competitors_slug UNIQUE (slug)
);

CREATE TABLE sources (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    source_type source_type NOT NULL DEFAULT 'mock',
    source_key text NOT NULL DEFAULT 'mock',
    base_url text,
    config jsonb NOT NULL DEFAULT '{}',
    is_enabled boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_sources_name UNIQUE (name)
);

CREATE TABLE topics (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    slug text NOT NULL,
    description text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_topics_name UNIQUE (name),
    CONSTRAINT uq_topics_slug UNIQUE (slug)
);

-- ============================ Document pipeline ============================
CREATE TABLE documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id uuid NOT NULL REFERENCES sources(id) ON DELETE RESTRICT,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    doc_type doc_type NOT NULL,
    title text NOT NULL,
    url text,
    published_at timestamptz NOT NULL,
    raw_text text NOT NULL,
    summary text,
    language varchar(8) NOT NULL DEFAULT 'en',
    content_hash char(64) NOT NULL,
    version integer NOT NULL DEFAULT 1,
    supersedes_document_id uuid REFERENCES documents(id),
    status document_status NOT NULL DEFAULT 'pending',
    error_detail text,
    is_synthetic boolean NOT NULL DEFAULT false,
    metadata jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_documents_content_hash UNIQUE (content_hash),
    CONSTRAINT ck_documents_version CHECK (version >= 1),
    CONSTRAINT ck_documents_no_self_supersede CHECK (supersedes_document_id IS DISTINCT FROM id)
);

CREATE TABLE document_chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    text text NOT NULL,
    token_count integer NOT NULL,
    embedding vector(1536),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    section_path text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_chunks_document_id_chunk_index UNIQUE (document_id, chunk_index),
    CONSTRAINT ck_document_chunks_token_count CHECK (token_count > 0)
);

CREATE TABLE extracted_entities (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    entity_type entity_type NOT NULL,
    name text NOT NULL,
    normalized_name text NOT NULL,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    confidence numeric(4,3) NOT NULL,
    mention_count integer NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_extracted_entities_doc_type_name UNIQUE (document_id, entity_type, normalized_name),
    CONSTRAINT ck_extracted_entities_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE TABLE document_topics (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    topic_id uuid NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    confidence numeric(4,3) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_topics_document_id_topic_id UNIQUE (document_id, topic_id),
    CONSTRAINT ck_document_topics_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE TABLE events (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    event_type event_type NOT NULL,
    title text NOT NULL,
    summary text NOT NULL,
    event_date date,
    confidence numeric(4,3) NOT NULL,
    payload jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_events_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

-- ============================ Intelligence ============================
CREATE TABLE trends (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    topic_id uuid REFERENCES topics(id) ON DELETE SET NULL,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    title text NOT NULL,
    description text NOT NULL DEFAULT '',
    status trend_status NOT NULL DEFAULT 'emerging',
    z_score numeric(8,4) NOT NULL,
    doc_count integer NOT NULL DEFAULT 0,
    window_start date NOT NULL,
    window_end date NOT NULL,
    first_detected_at timestamptz NOT NULL DEFAULT now(),
    last_evaluated_at timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_trends_signal CHECK (topic_id IS NOT NULL OR competitor_id IS NOT NULL),
    CONSTRAINT ck_trends_window CHECK (window_end >= window_start)
);

CREATE TABLE trend_documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    trend_id uuid NOT NULL REFERENCES trends(id) ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    weight numeric(6,4) NOT NULL DEFAULT 1.0,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_trend_documents_trend_id_document_id UNIQUE (trend_id, document_id)
);

CREATE TABLE insights (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    insight_type insight_type NOT NULL,
    title text NOT NULL,
    body_markdown text NOT NULL,
    impact_level severity_level NOT NULL,
    confidence numeric(4,3) NOT NULL,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    event_id uuid REFERENCES events(id) ON DELETE SET NULL,
    trend_id uuid REFERENCES trends(id) ON DELETE SET NULL,
    payload jsonb NOT NULL DEFAULT '{}',
    created_by_agent text NOT NULL DEFAULT 'intelligence_agent',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_insights_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE TABLE alert_rules (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_by uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name text NOT NULL,
    description text NOT NULL DEFAULT '',
    condition jsonb NOT NULL,
    min_severity severity_level NOT NULL DEFAULT 'low',
    is_enabled boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_alert_rules_created_by_name UNIQUE (created_by, name)
);

CREATE TABLE alerts (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    alert_rule_id uuid REFERENCES alert_rules(id) ON DELETE SET NULL,
    event_id uuid REFERENCES events(id) ON DELETE SET NULL,
    trend_id uuid REFERENCES trends(id) ON DELETE SET NULL,
    title text NOT NULL,
    body text NOT NULL,
    severity severity_level NOT NULL,
    status alert_status NOT NULL DEFAULT 'open',
    acknowledged_by uuid REFERENCES users(id) ON DELETE SET NULL,
    acknowledged_at timestamptz,
    resolved_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_alerts_trigger CHECK (event_id IS NOT NULL OR trend_id IS NOT NULL)
);

CREATE TABLE briefings (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    briefing_date date NOT NULL,
    persona user_role NOT NULL,
    title text NOT NULL,
    body_markdown text NOT NULL,
    stats jsonb NOT NULL DEFAULT '{}',
    trace_id uuid,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_briefings_briefing_date_persona UNIQUE (briefing_date, persona),
    CONSTRAINT ck_briefings_persona CHECK (persona = ANY (ARRAY['analyst','product_manager','executive']::user_role[]))
);

-- ============================ Conversation, citation, operations ============================
CREATE TABLE chat_sessions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title text NOT NULL DEFAULT 'New conversation',
    langgraph_thread_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_chat_sessions_langgraph_thread_id UNIQUE (langgraph_thread_id)
);

CREATE TABLE chat_messages (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id uuid NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role chat_role NOT NULL,
    content text NOT NULL,
    retrieval_meta jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE citations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    chat_message_id uuid REFERENCES chat_messages(id) ON DELETE CASCADE,
    briefing_id uuid REFERENCES briefings(id) ON DELETE CASCADE,
    insight_id uuid REFERENCES insights(id) ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id uuid REFERENCES document_chunks(id) ON DELETE SET NULL,
    marker integer NOT NULL,
    quote text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_citations_one_parent CHECK (num_nonnulls(chat_message_id, briefing_id, insight_id) = 1)
);

CREATE TABLE ingestion_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id uuid NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    status run_status NOT NULL DEFAULT 'running',
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    docs_discovered integer NOT NULL DEFAULT 0,
    docs_ingested integer NOT NULL DEFAULT 0,
    docs_failed integer NOT NULL DEFAULT 0,
    error_detail text,
    stats jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE llm_calls (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    trace_id uuid NOT NULL,
    agent text NOT NULL,
    node text NOT NULL,
    model text NOT NULL,
    prompt_tokens integer NOT NULL DEFAULT 0,
    completion_tokens integer NOT NULL DEFAULT 0,
    cost_usd numeric(10,6) NOT NULL DEFAULT 0,
    latency_ms integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE audit_log (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid REFERENCES users(id) ON DELETE SET NULL,
    action text NOT NULL,
    resource_type text NOT NULL,
    resource_id uuid,
    detail jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
"""


INDEXES = r"""
-- documents
CREATE INDEX ix_documents_published_at ON documents (published_at DESC);
CREATE INDEX ix_documents_doc_type_published_at ON documents (doc_type, published_at DESC);
CREATE INDEX ix_documents_competitor_id_published_at ON documents (competitor_id, published_at DESC);
CREATE INDEX ix_documents_status ON documents (status) WHERE status IN ('pending','failed');
CREATE INDEX ix_documents_metadata ON documents USING gin (metadata jsonb_path_ops);
CREATE INDEX ix_documents_supersedes_document_id ON documents (supersedes_document_id) WHERE supersedes_document_id IS NOT NULL;

-- document_chunks (HNSW embedding index lives in 0003)
CREATE INDEX ix_document_chunks_tsv ON document_chunks USING gin (tsv);

-- extracted_entities
CREATE INDEX ix_extracted_entities_normalized_name ON extracted_entities (normalized_name);
CREATE INDEX ix_extracted_entities_competitor_id ON extracted_entities (competitor_id);

-- document_topics
CREATE INDEX ix_document_topics_topic_id ON document_topics (topic_id);

-- events
CREATE INDEX ix_events_event_type_event_date ON events (event_type, event_date DESC);
CREATE INDEX ix_events_competitor_id_event_date ON events (competitor_id, event_date DESC);
CREATE INDEX ix_events_payload ON events USING gin (payload jsonb_path_ops);

-- trends
CREATE INDEX ix_trends_status_last_evaluated_at ON trends (status, last_evaluated_at DESC);

-- insights
CREATE INDEX ix_insights_insight_type_created_at ON insights (insight_type, created_at DESC);

-- alerts
CREATE INDEX ix_alerts_status_severity_created_at ON alerts (status, severity, created_at DESC);

-- chat_messages
CREATE INDEX ix_chat_messages_session_id_created_at ON chat_messages (session_id, created_at);

-- citations
CREATE INDEX ix_citations_document_id ON citations (document_id);
CREATE INDEX ix_citations_chat_message_id ON citations (chat_message_id) WHERE chat_message_id IS NOT NULL;

-- ingestion_runs
CREATE INDEX ix_ingestion_runs_source_id_started_at ON ingestion_runs (source_id, started_at DESC);

-- llm_calls
CREATE INDEX ix_llm_calls_trace_id ON llm_calls (trace_id);
CREATE INDEX ix_llm_calls_agent_created_at ON llm_calls (agent, created_at);

-- audit_log
CREATE INDEX ix_audit_log_user_id_created_at ON audit_log (user_id, created_at DESC);
CREATE INDEX ix_audit_log_resource ON audit_log (resource_type, resource_id);
"""


def _execute_each(sql_block: str) -> None:
    """Execute each ``;``-terminated statement separately.

    The asyncpg driver cannot prepare multiple commands in one statement, so the
    DDL/INDEX blocks (which contain no ``$$`` function bodies — those live in
    0001) are split on ``;`` and run one at a time.

    GUARD: statements are split on bare ``;`` — never add DDL that contains a
    semicolon inside a string literal, predicate, or function body to these
    blocks.  Use a discrete ``op.execute()`` call for any such statement.
    """
    for statement in sql_block.split(";"):
        stripped = statement.strip()
        # Skip blanks and comment-only fragments.
        lines = [
            ln
            for ln in stripped.splitlines()
            if ln.strip() and not ln.strip().startswith("--")
        ]
        if not lines:
            continue
        op.execute(stripped)


def upgrade() -> None:
    # NOTE: see _execute_each docstring — DDL/INDEXES must not contain ';' inside literals.
    _execute_each(DDL)
    _execute_each(INDEXES)

    # 5.1 — per-table updated_at triggers.
    for table in UPDATED_AT_TABLES:
        op.execute(
            f"CREATE TRIGGER trg_{table}_updated_at BEFORE UPDATE ON {table} "
            f"FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
        )

    # 5.3 — documents content immutability guard.
    op.execute(
        """
        CREATE TRIGGER documents_immutable_content
        BEFORE UPDATE ON documents
        FOR EACH ROW WHEN (OLD.raw_text IS DISTINCT FROM NEW.raw_text
                        OR OLD.content_hash IS DISTINCT FROM NEW.content_hash)
        EXECUTE FUNCTION reject_mutation();
        """
    )

    # 13.4 — audit_log append-only guard.
    op.execute(
        """
        CREATE TRIGGER audit_log_append_only
        BEFORE UPDATE OR DELETE ON audit_log
        FOR EACH ROW EXECUTE FUNCTION reject_audit_mutation();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS audit_log_append_only ON audit_log")
    op.execute("DROP TRIGGER IF EXISTS documents_immutable_content ON documents")
    for table in UPDATED_AT_TABLES:
        op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_updated_at ON {table}")

    for table in reversed(TABLES_IN_ORDER):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
