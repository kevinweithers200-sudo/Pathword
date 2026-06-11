import { useQuery } from "@tanstack/react-query";

import { type CursorPage, fetchPage, type QueryValue } from "@/lib/api";
import type { EventResponse } from "@/lib/types";

/**
 * One page of events (default 50), filtered by the given params (e.g.
 * `{ competitorId }` for a competitor timeline, `{ minConfidence }` for the
 * dashboard's high-confidence list). Returns just the items.
 */
export function useEvents(params: Record<string, QueryValue> = {}) {
  return useQuery({
    queryKey: ["events", params],
    queryFn: () => fetchPage<EventResponse>("/events", { limit: 50, ...params }),
    select: (page: CursorPage<EventResponse>) => page.items,
  });
}
