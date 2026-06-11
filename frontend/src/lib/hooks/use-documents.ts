import { useInfiniteQuery, useQuery } from "@tanstack/react-query";

import { apiFetch, type CursorPage, fetchPage } from "@/lib/api";
import type { DocumentDetail, DocumentListItem } from "@/lib/types";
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

/** A single document with its entities/topics/events tabs (§7.6, /documents/[id]). */
export function useDocument(documentId: string) {
  return useQuery({
    queryKey: ["document", documentId],
    queryFn: () => apiFetch<DocumentDetail>(`/documents/${documentId}`),
    enabled: Boolean(documentId),
  });
}

/** One page of a competitor's documents (the "related documents" list on a profile). */
export function useCompetitorDocuments(competitorId: string) {
  return useQuery({
    queryKey: ["documents", "by-competitor", competitorId],
    queryFn: () => fetchPage<DocumentListItem>("/documents", { competitorId, limit: 25 }),
    select: (page: CursorPage<DocumentListItem>) => page.items,
    enabled: Boolean(competitorId),
  });
}
