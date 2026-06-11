import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { apiFetch, type CursorPage, fetchPage } from "@/lib/api";
import type { AlertRuleCreate, AlertRuleResponse, AlertRuleUpdate } from "@/lib/types";

/** The caller's alert rules (one page; rules are few). Returns the items. */
export function useAlertRules() {
  return useQuery({
    queryKey: ["alert-rules"],
    queryFn: () => fetchPage<AlertRuleResponse>("/alert-rules", { limit: 100 }),
    select: (page: CursorPage<AlertRuleResponse>) => page.items,
  });
}

export function useCreateAlertRule() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: AlertRuleCreate) =>
      apiFetch<AlertRuleResponse>("/alert-rules", { method: "POST", json: body }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["alert-rules"] }),
  });
}

export function useUpdateAlertRule() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: AlertRuleUpdate }) =>
      apiFetch<AlertRuleResponse>(`/alert-rules/${id}`, { method: "PATCH", json: body }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["alert-rules"] }),
  });
}

export function useDeleteAlertRule() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => apiFetch<void>(`/alert-rules/${id}`, { method: "DELETE" }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["alert-rules"] }),
  });
}
