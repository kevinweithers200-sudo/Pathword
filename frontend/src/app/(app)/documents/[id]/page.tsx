"use client";

import { useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, ExternalLink } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { eventTypeIcon } from "@/components/common/event-meta";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { formatConfidence, formatDate, titleCase } from "@/lib/format";
import { useDocument } from "@/lib/hooks/use-documents";

type TabKey = "entities" | "topics" | "events";

const MARKDOWN_CLASS =
  "max-w-none text-sm leading-relaxed [&_h1]:mb-3 [&_h1]:mt-0 [&_h1]:text-xl [&_h1]:font-semibold " +
  "[&_h2]:mb-2 [&_h2]:mt-6 [&_h2]:text-lg [&_h2]:font-semibold [&_h3]:mb-2 [&_h3]:mt-5 [&_h3]:font-semibold " +
  "[&_p]:my-3 [&_ul]:my-3 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-3 [&_ol]:list-decimal [&_ol]:pl-5 " +
  "[&_li]:my-1 [&_strong]:font-semibold [&_a]:text-primary [&_a]:underline [&_blockquote]:border-l-2 " +
  "[&_blockquote]:pl-4 [&_blockquote]:text-muted-foreground [&_table]:my-3 [&_th]:px-2 [&_th]:text-left [&_td]:px-2";

export default function DocumentDetailPage() {
  const params = useParams<{ id: string }>();
  const { data: doc, isLoading, isError, refetch } = useDocument(params.id);
  const [tab, setTab] = useState<TabKey>("entities");

  if (isLoading) {
    return (
      <div className="mx-auto max-w-5xl">
        <CardsSkeleton count={3} />
      </div>
    );
  }
  if (isError || !doc) {
    return (
      <div className="mx-auto max-w-5xl">
        <ErrorState message="Could not load this document." onRetry={() => void refetch()} />
      </div>
    );
  }

  const tabs: { key: TabKey; label: string; count: number }[] = [
    { key: "entities", label: "Entities", count: doc.entities.length },
    { key: "topics", label: "Topics", count: doc.topics.length },
    { key: "events", label: "Events", count: doc.events.length },
  ];

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <Link
        href="/feed"
        className="inline-flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground"
      >
        <ArrowLeft className="size-4" />
        Feed
      </Link>

      <div>
        <h1 className="text-2xl font-semibold leading-tight tracking-tight">{doc.title}</h1>
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-muted-foreground">
          <Badge variant="secondary">{titleCase(doc.docType)}</Badge>
          {doc.competitorName && doc.competitorId ? (
            <Link href={`/competitors/${doc.competitorId}`} className="font-medium text-foreground hover:underline">
              {doc.competitorName}
            </Link>
          ) : null}
          <span>{doc.sourceName}</span>
          <span>{formatDate(doc.publishedAt)}</span>
          {doc.isSynthetic ? <Badge variant="outline">synthetic</Badge> : null}
          {doc.url ? (
            <a
              href={doc.url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-primary hover:underline"
            >
              source <ExternalLink className="size-3" />
            </a>
          ) : null}
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Markdown body */}
        <Card className="lg:col-span-2">
          <CardContent className="pt-6">
            <div className={MARKDOWN_CLASS}>
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{doc.bodyMarkdown}</ReactMarkdown>
            </div>
          </CardContent>
        </Card>

        {/* Sidebar tabs */}
        <Card className="h-fit">
          <div className="flex border-b">
            {tabs.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => setTab(t.key)}
                className={cn(
                  "flex-1 px-3 py-2.5 text-xs font-medium transition-colors",
                  tab === t.key
                    ? "border-b-2 border-primary text-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {t.label} ({t.count})
              </button>
            ))}
          </div>
          <CardContent className="pt-4">
            {tab === "entities" ? (
              doc.entities.length === 0 ? (
                <EmptyState title="No entities extracted" />
              ) : (
                <ul className="space-y-2">
                  {doc.entities.map((e) => (
                    <li key={e.id} className="flex items-center justify-between gap-2 text-sm">
                      <span className="min-w-0 truncate">
                        {e.name}
                        <span className="ml-2 text-xs text-muted-foreground">
                          {titleCase(e.entityType)}
                        </span>
                      </span>
                      <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                        {formatConfidence(e.confidence)}
                      </span>
                    </li>
                  ))}
                </ul>
              )
            ) : tab === "topics" ? (
              doc.topics.length === 0 ? (
                <EmptyState title="No topics classified" />
              ) : (
                <ul className="space-y-2">
                  {doc.topics.map((t) => (
                    <li key={t.topicId} className="flex items-center justify-between gap-2 text-sm">
                      <span className="min-w-0 truncate">{t.name}</span>
                      <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                        {formatConfidence(t.confidence)}
                      </span>
                    </li>
                  ))}
                </ul>
              )
            ) : doc.events.length === 0 ? (
              <EmptyState title="No events extracted" />
            ) : (
              <ul className="space-y-3">
                {doc.events.map((ev) => {
                  const Icon = eventTypeIcon(ev.eventType);
                  return (
                    <li key={ev.id} className="flex gap-2">
                      <Icon className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <Badge variant="outline" className="text-[10px]">
                            {titleCase(ev.eventType)}
                          </Badge>
                          <span className="text-xs text-muted-foreground">
                            {formatDate(ev.eventDate)}
                          </span>
                        </div>
                        <p className="mt-0.5 text-sm leading-snug">{ev.title}</p>
                      </div>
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
