"use client";

import { useMemo } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Bell, FileText, Newspaper, TrendingUp } from "lucide-react";

import { trendVelocityPoints, VelocityArea } from "@/components/charts/velocity-area";
import { eventTypeIcon } from "@/components/common/event-meta";
import { PageHeader } from "@/components/common/page-header";
import { EmptyState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { type CursorPage, fetchPage } from "@/lib/api";
import { useUnreadAlertCount } from "@/lib/hooks/use-alerts";
import { useLatestBriefing } from "@/lib/hooks/use-briefings";
import { useEvents } from "@/lib/hooks/use-events";
import { useTrends } from "@/lib/hooks/use-trends";
import { formatConfidence, formatDate, formatRelativeTime, titleCase } from "@/lib/format";
import type { DocumentListItem } from "@/lib/types";
import { useAuthStore } from "@/stores/auth-store";

function KpiCard({
  label,
  value,
  hint,
  icon: Icon,
  loading,
}: {
  label: string;
  value: string | number;
  hint?: string;
  icon: typeof Bell;
  loading?: boolean;
}) {
  return (
    <Card className="p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs text-muted-foreground">{label}</span>
        <Icon className="size-4 text-muted-foreground" />
      </div>
      {loading ? (
        <Skeleton className="mt-2 h-8 w-16" />
      ) : (
        <div className="mt-1 text-3xl font-semibold tabular-nums">{value}</div>
      )}
      {hint ? <div className="mt-1 text-xs text-muted-foreground">{hint}</div> : null}
    </Card>
  );
}

export default function DashboardPage() {
  const user = useAuthStore((s) => s.user);

  const since = useMemo(() => {
    const d = new Date();
    d.setDate(d.getDate() - 1);
    return d.toISOString().slice(0, 10);
  }, []);

  const docs24h = useQuery({
    queryKey: ["documents", "count-24h", since],
    queryFn: () => fetchPage<DocumentListItem>("/documents", { from: since, limit: 100 }),
  });
  const unread = useUnreadAlertCount();
  const trends = useTrends();
  const briefing = useLatestBriefing();
  const events = useEvents({ minConfidence: 0.85, limit: 8 });

  const docs24hValue = docs24h.data
    ? docs24h.data.hasMore
      ? "100+"
      : (docs24h.data as CursorPage<DocumentListItem>).items.length
    : "—";

  const topTrend = trends.data?.[0];
  const chartData = topTrend
    ? trendVelocityPoints(topTrend.windowStart, topTrend.velocitySeries)
    : [];

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <PageHeader
        title={`Welcome, ${user?.role ?? "guest"}`}
        description="Your competitive intelligence at a glance."
      />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <KpiCard
          label="Documents (24h)"
          value={docs24hValue}
          icon={Newspaper}
          loading={docs24h.isLoading}
        />
        <KpiCard
          label="Open alerts"
          value={unread.data?.count ?? 0}
          icon={Bell}
          loading={unread.isLoading}
        />
        <KpiCard
          label="Active trends"
          value={trends.data?.length ?? 0}
          icon={TrendingUp}
          loading={trends.isLoading}
        />
        <KpiCard
          label="Latest briefing"
          value={briefing.data ? formatRelativeTime(briefing.data.createdAt) : "None"}
          hint={briefing.data ? titleCase(briefing.data.persona) : undefined}
          icon={FileText}
          loading={briefing.isLoading}
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Topic velocity</CardTitle>
          </CardHeader>
          <CardContent>
            {trends.isLoading ? (
              <Skeleton className="h-[240px] w-full" />
            ) : chartData.length > 0 && topTrend ? (
              <>
                <p className="mb-2 text-sm text-muted-foreground">
                  {topTrend.title} · z-score {topTrend.zScore.toFixed(1)}
                </p>
                <VelocityArea data={chartData} />
              </>
            ) : (
              <EmptyState
                title="No active trends yet"
                description="Trend velocity appears here once the detector flags accelerating topics."
                icon={TrendingUp}
              />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>High-confidence events</CardTitle>
          </CardHeader>
          <CardContent>
            {events.isLoading ? (
              <div className="space-y-3">
                {Array.from({ length: 5 }).map((_, i) => (
                  <Skeleton key={i} className="h-10 w-full" />
                ))}
              </div>
            ) : !events.data || events.data.length === 0 ? (
              <EmptyState title="No events yet" />
            ) : (
              <ul className="space-y-3">
                {events.data.map((ev) => {
                  const Icon = eventTypeIcon(ev.eventType);
                  return (
                    <li key={ev.id}>
                      <Link
                        href={`/documents/${ev.documentId}`}
                        className="flex gap-2 hover:text-primary"
                      >
                        <Icon className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                        <div className="min-w-0">
                          <p className="line-clamp-2 text-sm leading-snug">{ev.title}</p>
                          <div className="mt-0.5 flex items-center gap-2 text-xs text-muted-foreground">
                            {ev.competitorName ? <span>{ev.competitorName}</span> : null}
                            <span>{formatDate(ev.eventDate)}</span>
                            <Badge variant="outline" className="text-[10px]">
                              {formatConfidence(ev.confidence)}
                            </Badge>
                          </div>
                        </div>
                      </Link>
                    </li>
                  );
                })}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
