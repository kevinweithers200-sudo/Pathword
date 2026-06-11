"use client";

import { useState } from "react";
import Link from "next/link";
import { TrendingUp, X } from "lucide-react";

import { Sparkline } from "@/components/charts/sparkline";
import { PageHeader } from "@/components/common/page-header";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { formatDate, titleCase } from "@/lib/format";
import { useTrend, useTrends } from "@/lib/hooks/use-trends";

function EvidenceDrawer({ trendId, onClose }: { trendId: string; onClose: () => void }) {
  const { data, isLoading, isError } = useTrend(trendId);
  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="absolute inset-0 bg-black/50" onClick={onClose} aria-hidden />
      <aside className="relative z-10 flex h-full w-full max-w-md flex-col border-l bg-card shadow-xl">
        <div className="flex items-center justify-between border-b p-4">
          <h2 className="font-semibold">Evidence</h2>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close">
            <X className="size-4" />
          </Button>
        </div>
        <div className="flex-1 overflow-y-auto p-4">
          {isLoading ? (
            <CardsSkeleton count={4} />
          ) : isError || !data ? (
            <ErrorState message="Could not load trend evidence." />
          ) : (
            <>
              <h3 className="font-medium leading-snug">{data.title}</h3>
              <p className="mt-1 text-sm text-muted-foreground">{data.description}</p>
              <p className="mt-4 mb-2 text-xs font-medium uppercase text-muted-foreground">
                {data.evidence.length} linked document{data.evidence.length === 1 ? "" : "s"}
              </p>
              <ul className="divide-y">
                {data.evidence.map((ev) => (
                  <li key={ev.documentId}>
                    <Link
                      href={`/documents/${ev.documentId}`}
                      className="flex items-center justify-between gap-3 py-2.5 hover:text-primary"
                    >
                      <span className="min-w-0 truncate text-sm">{ev.title}</span>
                      <span className="shrink-0 text-xs text-muted-foreground">
                        {formatDate(ev.publishedAt)}
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}

export default function TrendsPage() {
  const { data, isLoading, isError, refetch } = useTrends();
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <div className="mx-auto max-w-5xl">
      <PageHeader
        title="Trends"
        description="Accelerating topics and competitors, with the evidence behind each."
      />

      {isLoading ? (
        <CardsSkeleton count={4} />
      ) : isError ? (
        <ErrorState message="Could not load trends." onRetry={() => void refetch()} />
      ) : !data || data.length === 0 ? (
        <EmptyState
          title="No trends detected yet"
          description="Trends appear when a topic or competitor's document velocity spikes above its baseline."
          icon={TrendingUp}
        />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          {data.map((trend) => (
            <Card key={trend.id} className="flex flex-col gap-3 p-4">
              <div className="flex items-start justify-between gap-2">
                <h3 className="font-medium leading-snug">{trend.title}</h3>
                <Badge variant="secondary" className="shrink-0">
                  {titleCase(trend.status)}
                </Badge>
              </div>
              <p className="line-clamp-2 text-sm text-muted-foreground">{trend.description}</p>
              <div className="h-10">
                <Sparkline values={trend.velocitySeries} />
              </div>
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>
                  z-score <span className="font-medium text-foreground">{trend.zScore.toFixed(1)}</span>{" "}
                  · {trend.docCount} docs
                </span>
                <Button variant="outline" size="sm" onClick={() => setOpenId(trend.id)}>
                  Evidence
                </Button>
              </div>
            </Card>
          ))}
        </div>
      )}

      {openId ? <EvidenceDrawer trendId={openId} onClose={() => setOpenId(null)} /> : null}
    </div>
  );
}
