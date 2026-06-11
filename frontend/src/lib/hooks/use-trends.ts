import { useQuery } from "@tanstack/react-query";

import { apiFetch, type CursorPage, fetchPage } from "@/lib/api";
import type { TrendDetail, TrendResponse } from "@/lib/types";

/** All trends (one page; trend volume is low). Returns the items. */
export function useTrends() {
  return useQuery({
    queryKey: ["trends", "list"],
    queryFn: () => fetchPage<TrendResponse>("/trends", { limit: 100 }),
    select: (page: CursorPage<TrendResponse>) => page.items,
  });
}

/** A single trend with its evidence documents (the evidence drawer, §4.5). */
export function useTrend(trendId: string | null) {
  return useQuery({
    queryKey: ["trend", trendId],
    queryFn: () => apiFetch<TrendDetail>(`/trends/${trendId}`),
    enabled: Boolean(trendId),
  });
}
