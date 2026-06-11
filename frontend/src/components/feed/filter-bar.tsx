"use client";

import { X } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useCompetitors } from "@/lib/hooks/use-competitors";
import { useTopics } from "@/lib/hooks/use-topics";
import { cn } from "@/lib/utils";
import { titleCase } from "@/lib/format";
import { useFiltersStore } from "@/stores/filters-store";

/** The fixed doc-type enum (no endpoint — it is a static taxonomy). */
const DOC_TYPES = [
  "press_release",
  "news_article",
  "regulatory_announcement",
  "earnings_call",
  "product_launch",
] as const;

const selectClass =
  "h-8 rounded-md border border-input bg-background px-2 text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";

/** Feed filter bar bound to the Zustand filters-store (§11 feed). */
export function FilterBar() {
  const docTypes = useFiltersStore((s) => s.docTypes);
  const competitorId = useFiltersStore((s) => s.competitorId);
  const topicId = useFiltersStore((s) => s.topicId);
  const from = useFiltersStore((s) => s.from);
  const to = useFiltersStore((s) => s.to);
  const toggleDocType = useFiltersStore((s) => s.toggleDocType);
  const setCompetitorId = useFiltersStore((s) => s.setCompetitorId);
  const setTopicId = useFiltersStore((s) => s.setTopicId);
  const setFrom = useFiltersStore((s) => s.setFrom);
  const setTo = useFiltersStore((s) => s.setTo);
  const reset = useFiltersStore((s) => s.reset);

  const competitors = useCompetitors();
  const topics = useTopics();

  const hasFilters =
    docTypes.length > 0 || competitorId !== null || topicId !== null || from !== null || to !== null;

  return (
    <div className="mb-4 space-y-3 rounded-xl border bg-card p-4">
      <div className="flex flex-wrap gap-2">
        {DOC_TYPES.map((dt) => {
          const active = docTypes.includes(dt);
          return (
            <button
              key={dt}
              type="button"
              onClick={() => toggleDocType(dt)}
              aria-pressed={active}
            >
              <Badge
                variant={active ? "default" : "outline"}
                className={cn("cursor-pointer", !active && "hover:bg-accent")}
              >
                {titleCase(dt)}
              </Badge>
            </button>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          Competitor
          <select
            className={selectClass}
            value={competitorId ?? ""}
            onChange={(e) => setCompetitorId(e.target.value || null)}
          >
            <option value="">All</option>
            {(competitors.data ?? []).map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>

        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          Topic
          <select
            className={selectClass}
            value={topicId ?? ""}
            onChange={(e) => setTopicId(e.target.value || null)}
          >
            <option value="">All</option>
            {(topics.data ?? []).map((t) => (
              <option key={t.id} value={t.id}>
                {t.name}
              </option>
            ))}
          </select>
        </label>

        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          From
          <input
            type="date"
            className={selectClass}
            value={from ?? ""}
            onChange={(e) => setFrom(e.target.value || null)}
          />
        </label>

        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          To
          <input
            type="date"
            className={selectClass}
            value={to ?? ""}
            onChange={(e) => setTo(e.target.value || null)}
          />
        </label>

        {hasFilters ? (
          <Button variant="ghost" size="sm" onClick={reset}>
            <X className="size-4" />
            Clear
          </Button>
        ) : null}
      </div>
    </div>
  );
}
