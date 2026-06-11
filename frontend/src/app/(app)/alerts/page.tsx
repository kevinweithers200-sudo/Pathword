"use client";

import { BellOff, Check } from "lucide-react";

import { PageHeader } from "@/components/common/page-header";
import { SeverityBadge } from "@/components/common/severity";
import { CardsSkeleton, EmptyState, ErrorState } from "@/components/common/states";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { formatRelativeTime } from "@/lib/format";
import { useAcknowledgeAlert, useAlerts } from "@/lib/hooks/use-alerts";
import type { AlertResponse } from "@/lib/types";

const SEVERITY_ORDER = ["critical", "high", "medium", "low"];

function AlertCard({ alert, onAck, acking }: { alert: AlertResponse; onAck: () => void; acking: boolean }) {
  const open = alert.status === "open";
  return (
    <Card className="flex items-start justify-between gap-3 p-4">
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <SeverityBadge severity={alert.severity} />
          <span className="text-xs text-muted-foreground">{formatRelativeTime(alert.createdAt)}</span>
        </div>
        <h3 className="mt-1.5 font-medium leading-snug">{alert.title}</h3>
        <p className="mt-0.5 line-clamp-2 text-sm text-muted-foreground">{alert.body}</p>
      </div>
      {open ? (
        <Button variant="outline" size="sm" onClick={onAck} disabled={acking} className="shrink-0">
          <Check className="size-4" />
          Acknowledge
        </Button>
      ) : (
        <span className="shrink-0 text-xs text-muted-foreground">acknowledged</span>
      )}
    </Card>
  );
}

export default function AlertsPage() {
  const { data, isLoading, isError, refetch } = useAlerts();
  const acknowledge = useAcknowledgeAlert();

  if (isLoading) {
    return (
      <div className="mx-auto max-w-4xl">
        <PageHeader title="Alerts" />
        <CardsSkeleton count={5} />
      </div>
    );
  }
  if (isError) {
    return (
      <div className="mx-auto max-w-4xl">
        <PageHeader title="Alerts" />
        <ErrorState message="Could not load alerts." onRetry={() => void refetch()} />
      </div>
    );
  }

  const alerts = data ?? [];
  const open = alerts.filter((a) => a.status === "open");
  const acknowledged = alerts.filter((a) => a.status !== "open");
  const openGroups = SEVERITY_ORDER.map((sev) => ({
    sev,
    items: open.filter((a) => a.severity === sev),
  })).filter((g) => g.items.length > 0);

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <PageHeader
        title="Alerts"
        description={`${open.length} unacknowledged · ${acknowledged.length} acknowledged`}
      />

      {alerts.length === 0 ? (
        <EmptyState
          title="No alerts yet"
          description="Alerts fire when events or trends match one of your alert rules."
          icon={BellOff}
        />
      ) : (
        <>
          {openGroups.map((group) => (
            <section key={group.sev} className="space-y-2">
              <h2 className="text-sm font-medium capitalize text-muted-foreground">
                {group.sev} ({group.items.length})
              </h2>
              <div className="grid gap-3">
                {group.items.map((alert) => (
                  <AlertCard
                    key={alert.id}
                    alert={alert}
                    acking={acknowledge.isPending}
                    onAck={() => acknowledge.mutate(alert.id)}
                  />
                ))}
              </div>
            </section>
          ))}

          {open.length === 0 ? (
            <EmptyState title="All caught up" description="No unacknowledged alerts." icon={Check} />
          ) : null}

          {acknowledged.length > 0 ? (
            <section className="space-y-2">
              <h2 className="text-sm font-medium text-muted-foreground">Acknowledged</h2>
              <div className="grid gap-3 opacity-70">
                {acknowledged.map((alert) => (
                  <AlertCard key={alert.id} alert={alert} acking={false} onAck={() => {}} />
                ))}
              </div>
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
