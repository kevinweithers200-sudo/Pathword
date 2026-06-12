# RBAC Matrix (§13.2.1)

The authoritative role × endpoint allow/deny grid for Pathword. This document is
the human-readable reference; its executable mirror is
`backend/tests/integration/test_rbac.py`, whose `CASES` table asserts the **403
boundary** for every role on every endpoint. The two are reviewed together — a
route added to one and not the other should fail review (and, for the guarded
endpoints, CI).

**Legend:** **R** read/list · **C** create · **U** update · **D** delete ·
**X** execute/trigger · **(own)** restricted to resources the caller created or that
are routed to them (enforced in the service layer, returns **404** not 403 to avoid
existence leaks) · **–** denied (**403 FORBIDDEN**). All routes are under `/api/v1`.

| Resource group | Endpoints | admin | analyst | product_manager | executive |
|---|---|---|---|---|---|
| Health | `GET /health` | public | public | public | public |
| Auth | `POST /auth/login`, `POST /auth/refresh` | public | public | public | public |
| Auth (logout) | `POST /auth/logout` | X | X | X | X |
| Profile | `GET /users/me` | R | R | R | R |
| Documents | `GET /documents`, `GET /documents/{id}` | R | R | R | R |
| Search | `POST /search` | X | X | X | X |
| Chat | `POST /chat/sessions`, `GET /chat/sessions`, `GET /chat/sessions/{id}`, `POST /chat/sessions/{id}/messages`, `DELETE /chat/sessions/{id}` | C, R(own), X(own), D(own) | C, R(own), X(own), D(own) | C, R(own), X(own), D(own) | C, R(own), X(own), D(own) |
| Competitors | `GET /competitors`, `GET /competitors/{id}` | R | R | R | R |
| Events | `GET /events` | R | R | R | R |
| Trends | `GET /trends`, `GET /trends/{id}` | R | R | R | R |
| Insights | `GET /insights`, `POST /insights` | R, X | R, X | R, X | R, X |
| Alerts | `GET /alerts`, `PATCH /alerts/{id}` | R, U | R, U | R, U | R, U |
| Alert rules | `GET /alert-rules`, `POST /alert-rules`, `PATCH /alert-rules/{id}`, `DELETE /alert-rules/{id}` | C, R(all), U(any), D(any) | C, R(own), U(own), D(own) | C, R(own), U(own), D(own) | C, R(own), U(own), D(own) |
| Briefings | `GET /briefings`, `GET /briefings/latest`, `POST /briefings` (regenerate) | R, X | R, X | R | R |
| Ingestion admin | `POST /admin/ingestion/runs`, `GET /admin/ingestion/runs`, `GET /admin/ingestion/runs/{id}` | R, X | – | – | – |
| Jobs admin | `POST /admin/jobs/{jobName}` | X | – | – | – |
| LLM usage | `GET /admin/llm-usage` | R | – | – | – |
| Audit log | `GET /admin/audit-log` | R | – | – | – |

## Notes

- **The only role-differentiated endpoints** are `POST /briefings` (admin + analyst
  only; product_manager / executive → 403) and everything under `/admin/*`
  (admin-only). Every other endpoint is open to all four authenticated roles; the
  differences between roles on the read surfaces are *content* (e.g. the briefing
  persona variant), not *access*.
- **Ownership (`own`) is not a role check.** Chat sessions are owner-only for every
  role including admin — a non-owner gets **404 SESSION_NOT_FOUND**, never 403, so a
  session's existence never leaks. Alert-rule update/delete are owner-or-admin; a
  non-owner non-admin gets 403, an unknown id gets 404.
- **Enforcement** is the single FastAPI dependency `require_roles(*roles)` in
  `backend/app/api/deps.py`, declared per route. It runs during dependency
  resolution, so a denied role receives 403 before the handler executes — even for an
  unknown id or an otherwise-malformed request.
- **Documents, competitors, events, trends, and insights have no write path for any
  role** (admin included): they are produced exclusively by the ingestion pipeline
  and the agents. `POST /insights` is a *request to run* the intelligence_agent, not a
  write of insight content.
- Frontend route guards are UX-only; every authorization decision is re-made
  server-side.
