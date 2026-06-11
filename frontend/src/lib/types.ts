/**
 * Domain model types — re-exported from the generated OpenAPI schema
 * (`src/types/api.ts`, produced by `pnpm generate:api`). Pages and hooks import
 * these instead of reaching into `components["schemas"]` directly, so a backend
 * contract change surfaces as a type error here (and in CI via the committed
 * generated file) rather than at runtime (§8 frontend, P5.0 generate:api).
 */

import type { components } from "@/types/api";

type Schemas = components["schemas"];

// Documents
export type DocumentListItem = Schemas["DocumentListItem"];
export type DocumentDetail = Schemas["DocumentDetail"];
export type DocumentEntityItem = Schemas["DocumentEntityItem"];
export type DocumentTopicItem = Schemas["DocumentTopicItem"];

// Events
export type EventResponse = Schemas["EventResponse"];

// Competitors
export type CompetitorResponse = Schemas["CompetitorResponse"];
export type CompetitorProfile = Schemas["CompetitorProfile"];
export type CompetitorStats = Schemas["CompetitorStats"];
export type RecentEventItem = Schemas["RecentEventItem"];
export type TopTopicStat = Schemas["TopTopicStat"];
export type WeekActivityStat = Schemas["WeekActivityStat"];

// Topics
export type TopicResponse = Schemas["TopicResponse"];

// Intelligence
export type TrendResponse = Schemas["TrendResponse"];
export type TrendDetail = Schemas["TrendDetail"];
export type TrendEvidenceItem = Schemas["TrendEvidenceItem"];
export type InsightResponse = Schemas["InsightResponse"];
export type AlertResponse = Schemas["AlertResponse"];
export type BriefingResponse = Schemas["BriefingResponse"];

// Alert rules
export type AlertRuleResponse = Schemas["AlertRuleResponse"];
export type AlertRuleCreate = Schemas["AlertRuleCreate"];
export type AlertRuleUpdate = Schemas["AlertRuleUpdate"];

// Chat
export type SessionSummary = Schemas["SessionSummary"];
export type SessionDetail = Schemas["SessionDetail"];
export type MessageDetail = Schemas["MessageDetail"];
export type CitationDetail = Schemas["CitationDetail"];

// Admin / ops
export type UserMeResponse = Schemas["UserMeResponse"];
export type IngestionRunResponse = Schemas["IngestionRunResponse"];
export type LlmUsageResponse = Schemas["LlmUsageResponse"];
