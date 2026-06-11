import { useQuery } from "@tanstack/react-query";

import { apiFetch, type CursorPage, fetchPage } from "@/lib/api";
import type { CompetitorProfile, CompetitorResponse } from "@/lib/types";

/**
 * All competitors (one page; the tracked set is small). Backs the competitors
 * directory and the feed/alert-rule filter dropdowns.
 */
export function useCompetitors() {
  return useQuery({
    queryKey: ["competitors", "all"],
    queryFn: () => fetchPage<CompetitorResponse>("/competitors", { limit: 100 }),
    select: (page: CursorPage<CompetitorResponse>) => page.items,
  });
}

/** A single competitor profile + windowed stats (§7.6.1). */
export function useCompetitorProfile(competitorId: string) {
  return useQuery({
    queryKey: ["competitor", competitorId],
    queryFn: () => apiFetch<CompetitorProfile>(`/competitors/${competitorId}`),
    enabled: Boolean(competitorId),
  });
}
