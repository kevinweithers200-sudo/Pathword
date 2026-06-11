"""SQLAlchemy models for Pathword (Section 5, Database Design).

Importing this package registers every table on ``Base.metadata`` so Alembic
autogenerate and ``alembic check`` see the full schema.
"""

from app.models.alert import Alert
from app.models.alert_rule import AlertRule
from app.models.audit_log import AuditLog
from app.models.base import Base
from app.models.briefing import Briefing
from app.models.chat import ChatMessage, ChatSession
from app.models.citation import Citation
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.event import Event
from app.models.extracted_entity import ExtractedEntity
from app.models.ingestion_run import IngestionRun
from app.models.insight import Insight
from app.models.llm_call import LLMCall
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from app.models.trend import Trend, TrendDocument
from app.models.user import User

__all__ = [
    "Base",
    "User",
    "Competitor",
    "Source",
    "Topic",
    "DocumentTopic",
    "Document",
    "DocumentChunk",
    "ExtractedEntity",
    "Event",
    "Trend",
    "TrendDocument",
    "Insight",
    "AlertRule",
    "Alert",
    "Briefing",
    "ChatSession",
    "ChatMessage",
    "Citation",
    "IngestionRun",
    "LLMCall",
    "AuditLog",
]
