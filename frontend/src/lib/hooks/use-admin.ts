import { useQuery } from "@tanstack/react-query";

import { type CursorPage, fetchPage } from "@/lib/api";
import type { IngestionRunResponse } from "@/lib/types";

/**
 * Ingestion run history (admin-only endpoint — gate the query with `enabled`
 * on the caller's role so non-admins never fire the request that 403s).
 */
export function useIngestionRuns(enabled: boolean) {
  return useQuery({
    queryKey: ["admin", "ingestion-runs"],
    queryFn: () => fetchPage<IngestionRunResponse>("/admin/ingestion/runs", { limit: 25 }),
    select: (page: CursorPage<IngestionRunResponse>) => page.items,
    enabled,
  });
}
