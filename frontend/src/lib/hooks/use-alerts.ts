import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { apiFetch, type CursorPage, fetchPage, type QueryValue } from "@/lib/api";
import type { AlertResponse } from "@/lib/types";

/** Unacknowledged-alert count for the nav badge (§11) — polled. */
export function useUnreadAlertCount() {
  return useQuery({
    queryKey: ["alerts", "unread-count"],
    queryFn: () => apiFetch<{ count: number }>("/alerts/unread-count"),
    refetchInterval: 30_000,
  });
}

/** One page of alerts (default 100), optionally filtered. Returns the items. */
export function useAlerts(params: Record<string, QueryValue> = {}) {
  return useQuery({
    queryKey: ["alerts", "list", params],
    queryFn: () => fetchPage<AlertResponse>("/alerts", { limit: 100, ...params }),
    select: (page: CursorPage<AlertResponse>) => page.items,
  });
}

/** Acknowledge an alert (PATCH /alerts/{id}); invalidates alert queries. */
export function useAcknowledgeAlert() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (alertId: string) =>
      apiFetch<AlertResponse>(`/alerts/${alertId}`, {
        method: "PATCH",
        json: { status: "acknowledged" },
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["alerts"] });
    },
  });
}
