"""Audit logging helper (§13.4 Auditability).

A single seam for writing the append-only ``audit_log`` rows that record every
security-relevant action. The row is added to the **caller's** session so it
commits in the SAME transaction as the action it records (§13.4) — the caller
owns the ``commit()``, and a rolled-back action rolls back its audit row with it.
Append-only is enforced in-database by the ``audit_log_append_only`` trigger
(migration 0002); this helper only ever INSERTs.

``action`` is a dotted name from the §13.4 catalog (e.g. ``alert.acknowledge``,
``alert_rule.create``, ``auth.login.failure``); ``detail`` is free-form jsonb
(snake_case keys per §7.6.4) passed through verbatim.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.audit_log import AuditLog


def record_audit(
    session: AsyncSession,
    *,
    action: str,
    resource_type: str,
    user_id: uuid.UUID | None = None,
    resource_id: uuid.UUID | None = None,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    """Add an ``audit_log`` row to ``session`` (the caller commits) and return it.

    The write is staged on the caller's session and only persisted when the caller
    commits, so it participates in the action's transaction. ``detail`` defaults to
    an empty object (the column's server default), matching the append-only contract.
    """
    entry = AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        detail=detail or {},
    )
    session.add(entry)
    return entry
