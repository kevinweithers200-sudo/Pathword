import { useQuery } from "@tanstack/react-query";

import { apiFetch } from "@/lib/api";
import type { TopicResponse } from "@/lib/types";

/** The topic taxonomy (plain list) — feed filter options + topic chips (§7.6). */
export function useTopics() {
  return useQuery({
    queryKey: ["topics"],
    queryFn: () => apiFetch<TopicResponse[]>("/topics"),
    staleTime: 5 * 60_000, // taxonomy is effectively static
  });
}
