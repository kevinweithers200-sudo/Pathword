import { useInfiniteQuery } from "@tanstack/react-query";

import { type CursorPage, fetchPage } from "@/lib/api";
import type { DocumentListItem } from "@/lib/types";
import type { FeedFilters } from "@/stores/filters-store";

/**
 * Infinite document feed (§11 feed). One cursor page per fetch; the query key
 * embeds the active filters so changing a filter starts a fresh paginated query.
 */
export function useDocumentsFeed(filters: FeedFilters) {
  return useInfiniteQuery({
    queryKey: ["documents", filters],
    initialPageParam: null as string | null,
    queryFn: ({ pageParam }) =>
      fetchPage<DocumentListItem>(
        "/documents",
        {
          docType: filters.docTypes,
          competitorId: filters.competitorId,
          topicId: filters.topicId,
          from: filters.from,
          to: filters.to,
        },
        pageParam,
      ),
    getNextPageParam: (lastPage: CursorPage<DocumentListItem>) => lastPage.nextCursor ?? undefined,
  });
}
