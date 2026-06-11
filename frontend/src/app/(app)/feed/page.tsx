"use client";

import { useEffect, useMemo, useRef } from "react";

import { DocumentCard } from "@/components/feed/document-card";
import { FilterBar } from "@/components/feed/filter-bar";
import { PageHeader } from "@/components/common/page-header";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Button } from "@/components/ui/button";
import { useDocumentsFeed } from "@/lib/hooks/use-documents";
import { useFiltersStore, type FeedFilters } from "@/stores/filters-store";

export default function FeedPage() {
  // Select primitives individually (a combined-object selector would return a
  // new reference each render and thrash zustand v5's snapshot check).
  const docTypes = useFiltersStore((s) => s.docTypes);
  const competitorId = useFiltersStore((s) => s.competitorId);
  const topicId = useFiltersStore((s) => s.topicId);
  const from = useFiltersStore((s) => s.from);
  const to = useFiltersStore((s) => s.to);
  const filters = useMemo<FeedFilters>(
    () => ({ docTypes, competitorId, topicId, from, to }),
    [docTypes, competitorId, topicId, from, to],
  );

  const {
    data,
    fetchNextPage,
    hasNextPage,
    isFetchingNextPage,
    isLoading,
    isError,
    refetch,
  } = useDocumentsFeed(filters);

  const sentinelRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = sentinelRef.current;
    if (!el || !hasNextPage) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0]?.isIntersecting && hasNextPage && !isFetchingNextPage) {
          void fetchNextPage();
        }
      },
      { rootMargin: "240px" },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage]);

  const items = data?.pages.flatMap((page) => page.items) ?? [];

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        title="Document Feed"
        description="Every ingested document, newest first. Filter by type, competitor, topic, or date."
      />
      <FilterBar />

      {isLoading ? (
        <CardsSkeleton count={6} />
      ) : isError ? (
        <ErrorState message="Could not load the document feed." onRetry={() => void refetch()} />
      ) : items.length === 0 ? (
        <EmptyState
          title="No documents match these filters"
          description="Try clearing a filter or widening the date range."
        />
      ) : (
        <div className="grid gap-3">
          {items.map((doc) => (
            <DocumentCard key={doc.id} doc={doc} />
          ))}
          <div ref={sentinelRef} aria-hidden className="h-1" />
          {isFetchingNextPage ? (
            <p className="py-3 text-center text-sm text-muted-foreground">Loading more…</p>
          ) : hasNextPage ? (
            <div className="flex justify-center py-2">
              <Button variant="outline" size="sm" onClick={() => void fetchNextPage()}>
                Load more
              </Button>
            </div>
          ) : (
            <p className="py-3 text-center text-xs text-muted-foreground">
              {items.length} document{items.length === 1 ? "" : "s"} — end of feed
            </p>
          )}
        </div>
      )}
    </div>
  );
}
