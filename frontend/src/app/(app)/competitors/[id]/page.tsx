"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, ExternalLink } from "lucide-react";

import { CHART_PALETTE, TopicDonut } from "@/components/charts/topic-donut";
import { eventTypeIcon } from "@/components/common/event-meta";
import { PageHeader } from "@/components/common/page-header";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useCompetitorDocuments } from "@/lib/hooks/use-documents";
import { useCompetitorProfile } from "@/lib/hooks/use-competitors";
import { useEvents } from "@/lib/hooks/use-events";
import { formatConfidence, formatDate, titleCase } from "@/lib/format";

function StatTile({ label, value }: { label: string; value: string | number }) {
  return (
    <Card className="p-4">
      <div className="text-2xl font-semibold tabular-nums">{value}</div>
      <div className="mt-1 text-xs text-muted-foreground">{label}</div>
    </Card>
  );
}

export default function CompetitorDetailPage() {
  const params = useParams<{ id: string }>();
  const id = params.id;

  const profile = useCompetitorProfile(id);
  const events = useEvents({ competitorId: id });
  const documents = useCompetitorDocuments(id);

  if (profile.isLoading) {
    return (
      <div className="mx-auto max-w-5xl">
        <CardsSkeleton count={4} />
      </div>
    );
  }
  if (profile.isError || !profile.data) {
    return (
      <div className="mx-auto max-w-5xl">
        <ErrorState message="Could not load this competitor." onRetry={() => void profile.refetch()} />
      </div>
    );
  }

  const c = profile.data;
  const stats = c.stats;
  const eventTotal = Object.values(stats.eventCountsByType).reduce((a, b) => a + b, 0);
  const donutData = stats.topTopics.map((t) => ({ name: t.name, value: t.documentCount }));

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <Link
        href="/competitors"
        className="inline-flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground"
      >
        <ArrowLeft className="size-4" />
        Competitors
      </Link>

      <div>
        <PageHeader title={c.name} description={c.description} />
        <div className="flex flex-wrap items-center gap-2">
          {c.website ? (
            <a
              href={c.website}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-sm text-primary hover:underline"
            >
              {c.website.replace(/^https?:\/\//, "")}
              <ExternalLink className="size-3" />
            </a>
          ) : null}
          {c.segments.map((s) => (
            <Badge key={s} variant="secondary">
              {s}
            </Badge>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        <StatTile label={`Documents (last ${stats.windowDays}d)`} value={stats.documentCount} />
        <StatTile label={`Events (last ${stats.windowDays}d)`} value={eventTotal} />
        <StatTile label="Tracked topics" value={stats.topTopics.length} />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Event timeline */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Event timeline</CardTitle>
          </CardHeader>
          <CardContent>
            {events.isLoading ? (
              <CardsSkeleton count={4} />
            ) : !events.data || events.data.length === 0 ? (
              <EmptyState title="No events recorded for this competitor" />
            ) : (
              <ol className="relative space-y-5 border-l pl-6">
                {events.data.map((ev) => {
                  const Icon = eventTypeIcon(ev.eventType);
                  return (
                    <li key={ev.id} className="relative">
                      <span className="absolute -left-[31px] flex size-6 items-center justify-center rounded-full border bg-card">
                        <Icon className="size-3" />
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant="outline">{titleCase(ev.eventType)}</Badge>
                        <span className="text-xs text-muted-foreground">
                          {formatDate(ev.eventDate)}
                        </span>
                        <span className="text-xs text-muted-foreground">
                          {formatConfidence(ev.confidence)} conf.
                        </span>
                      </div>
                      <Link
                        href={`/documents/${ev.documentId}`}
                        className="mt-1 block font-medium leading-snug hover:underline"
                      >
                        {ev.title}
                      </Link>
                      <p className="mt-0.5 line-clamp-2 text-sm text-muted-foreground">
                        {ev.summary}
                      </p>
                    </li>
                  );
                })}
              </ol>
            )}
          </CardContent>
        </Card>

        {/* Topic mix donut */}
        <Card>
          <CardHeader>
            <CardTitle>Topic mix</CardTitle>
          </CardHeader>
          <CardContent>
            {donutData.length === 0 ? (
              <EmptyState title="No topics yet" />
            ) : (
              <>
                <TopicDonut data={donutData} />
                <ul className="mt-3 space-y-1.5">
                  {donutData.map((d, i) => (
                    <li key={d.name} className="flex items-center justify-between text-xs">
                      <span className="flex items-center gap-2">
                        <span
                          className="size-2.5 rounded-full"
                          style={{ background: CHART_PALETTE[i % CHART_PALETTE.length] }}
                        />
                        {d.name}
                      </span>
                      <span className="tabular-nums text-muted-foreground">{d.value}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Related documents */}
      <Card>
        <CardHeader>
          <CardTitle>Related documents</CardTitle>
        </CardHeader>
        <CardContent>
          {documents.isLoading ? (
            <CardsSkeleton count={3} />
          ) : !documents.data || documents.data.length === 0 ? (
            <EmptyState title="No documents for this competitor" />
          ) : (
            <ul className="divide-y">
              {documents.data.map((doc) => (
                <li key={doc.id}>
                  <Link
                    href={`/documents/${doc.id}`}
                    className="flex items-center justify-between gap-3 py-2.5 hover:text-primary"
                  >
                    <span className="min-w-0 truncate text-sm font-medium">{doc.title}</span>
                    <span className="flex shrink-0 items-center gap-2 text-xs text-muted-foreground">
                      <Badge variant="secondary">{titleCase(doc.docType)}</Badge>
                      {formatDate(doc.publishedAt)}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
