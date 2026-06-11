"use client";

import { useState } from "react";
import { FileText } from "lucide-react";

import { Markdown } from "@/components/common/markdown";
import { PageHeader } from "@/components/common/page-header";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { formatDate } from "@/lib/format";
import { type Persona, useBriefings, useLatestBriefing } from "@/lib/hooks/use-briefings";
import { useAuthStore } from "@/stores/auth-store";

const PERSONAS: { key: Persona; label: string }[] = [
  { key: "analyst", label: "Analyst" },
  { key: "product_manager", label: "Product" },
  { key: "executive", label: "Executive" },
];

function roleToPersona(role: string | undefined): Persona {
  if (role === "product_manager") return "product_manager";
  if (role === "executive") return "executive";
  return "analyst";
}

export default function BriefingsPage() {
  const userRole = useAuthStore((s) => s.user?.role);
  const [persona, setPersona] = useState<Persona>(roleToPersona(userRole));

  const latest = useLatestBriefing(persona);
  const history = useBriefings(persona);

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeader
        title="Briefings"
        description="The daily intelligence briefing, composed per persona."
        actions={
          <div className="flex rounded-md border p-0.5">
            {PERSONAS.map((p) => (
              <button
                key={p.key}
                type="button"
                onClick={() => setPersona(p.key)}
                className={cn(
                  "rounded px-3 py-1 text-sm font-medium transition-colors",
                  persona === p.key
                    ? "bg-secondary text-secondary-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {p.label}
              </button>
            ))}
          </div>
        }
      />

      {latest.isLoading ? (
        <CardsSkeleton count={2} />
      ) : latest.isError ? (
        <ErrorState message="Could not load the briefing." onRetry={() => void latest.refetch()} />
      ) : !latest.data ? (
        <EmptyState
          title="No briefing for this persona yet"
          description="Briefings are composed daily from the latest events, trends, and alerts."
          icon={FileText}
        />
      ) : (
        <Card>
          <CardHeader>
            <CardTitle>{latest.data.title}</CardTitle>
            <p className="text-sm text-muted-foreground">
              {formatDate(latest.data.briefingDate)} · {persona.replace(/_/g, " ")}
            </p>
          </CardHeader>
          <CardContent>
            <Markdown>{latest.data.bodyMarkdown}</Markdown>
          </CardContent>
        </Card>
      )}

      {history.data && history.data.length > 1 ? (
        <Card>
          <CardHeader>
            <CardTitle>History</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="divide-y">
              {history.data.map((b) => (
                <li key={b.id} className="flex items-center justify-between gap-3 py-2.5 text-sm">
                  <span className="min-w-0 truncate">{b.title}</span>
                  <span className="shrink-0 text-xs text-muted-foreground">
                    {formatDate(b.briefingDate)}
                  </span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
