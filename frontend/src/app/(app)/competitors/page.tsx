"use client";

import Link from "next/link";

import { PageHeader } from "@/components/common/page-header";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { useCompetitors } from "@/lib/hooks/use-competitors";

export default function CompetitorsPage() {
  const { data, isLoading, isError, refetch } = useCompetitors();

  return (
    <div className="mx-auto max-w-5xl">
      <PageHeader
        title="Competitors"
        description="The tracked competitive set. Open one for its profile, event timeline, and topic mix."
      />

      {isLoading ? (
        <CardsSkeleton count={6} />
      ) : isError ? (
        <ErrorState message="Could not load competitors." onRetry={() => void refetch()} />
      ) : !data || data.length === 0 ? (
        <EmptyState title="No competitors tracked yet" />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {data.map((c) => (
            <Link key={c.id} href={`/competitors/${c.id}`} className="block">
              <Card className="flex h-full flex-col gap-2 p-4 transition-colors hover:border-primary/50">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="font-medium leading-snug">{c.name}</h3>
                  {c.ticker ? (
                    <Badge variant="outline" className="shrink-0 font-mono text-[10px]">
                      {c.ticker}
                    </Badge>
                  ) : null}
                </div>
                <p className="line-clamp-3 text-sm text-muted-foreground">{c.description}</p>
                {c.website ? (
                  <span className="mt-auto truncate text-xs text-muted-foreground">
                    {c.website.replace(/^https?:\/\//, "")}
                  </span>
                ) : null}
              </Card>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
