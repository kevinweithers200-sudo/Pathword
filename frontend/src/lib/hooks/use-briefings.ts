import { useQuery } from "@tanstack/react-query";

import { ApiClientError, apiFetch, type CursorPage, fetchPage } from "@/lib/api";
import type { BriefingResponse } from "@/lib/types";

export type Persona = "analyst" | "product_manager" | "executive";

/**
 * The latest briefing for a persona (defaults to the caller's role variant).
 * The endpoint 404s when no briefing exists yet — surfaced here as `null` data
 * rather than an error, so callers render an empty state instead of a failure.
 */
export function useLatestBriefing(persona?: Persona) {
  return useQuery({
    queryKey: ["briefing", "latest", persona ?? "self"],
    queryFn: async () => {
      const path = persona ? `/briefings/latest?persona=${persona}` : "/briefings/latest";
      try {
        return await apiFetch<BriefingResponse>(path);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 404) return null;
        throw err;
      }
    },
  });
}

/** Briefing history for a persona (newest first). Returns the items. */
export function useBriefings(persona?: Persona) {
  return useQuery({
    queryKey: ["briefings", "list", persona ?? "all"],
    queryFn: () => fetchPage<BriefingResponse>("/briefings", { limit: 50, persona: persona ?? null }),
    select: (page: CursorPage<BriefingResponse>) => page.items,
  });
}
