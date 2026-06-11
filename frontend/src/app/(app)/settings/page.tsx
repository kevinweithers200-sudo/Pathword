"use client";

import { useState } from "react";
import { Pencil, Trash2 } from "lucide-react";

import { PageHeader } from "@/components/common/page-header";
import { SeverityBadge } from "@/components/common/severity";
import { EmptyState, ErrorState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiClientError } from "@/lib/api";
import {
  useAlertRules,
  useCreateAlertRule,
  useDeleteAlertRule,
  useUpdateAlertRule,
} from "@/lib/hooks/use-alert-rules";
import { useIngestionRuns } from "@/lib/hooks/use-admin";
import { formatDateTime, titleCase } from "@/lib/format";
import { useAuthStore } from "@/stores/auth-store";

const EVENT_TYPES = [
  "product_launch",
  "acquisition",
  "partnership",
  "charter_approval",
  "ai_announcement",
  "funding",
  "regulatory_action",
  "executive_change",
  "market_entry",
];
const SEVERITIES = ["low", "medium", "high", "critical"] as const;

const inputClass =
  "h-9 rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";

interface FormState {
  id: string | null;
  name: string;
  description: string;
  eventTypes: string[];
  minSeverity: (typeof SEVERITIES)[number];
  enabled: boolean;
}

const BLANK_FORM: FormState = {
  id: null,
  name: "",
  description: "",
  eventTypes: [],
  minSeverity: "low",
  enabled: true,
};

function AlertRulesSection() {
  const rules = useAlertRules();
  const create = useCreateAlertRule();
  const update = useUpdateAlertRule();
  const remove = useDeleteAlertRule();

  const [form, setForm] = useState<FormState>(BLANK_FORM);
  const editing = form.id !== null;
  const pending = create.isPending || update.isPending;
  const submitError =
    create.error instanceof ApiClientError
      ? create.error.message
      : update.error instanceof ApiClientError
        ? update.error.message
        : null;

  function toggleEventType(value: string) {
    setForm((f) => ({
      ...f,
      eventTypes: f.eventTypes.includes(value)
        ? f.eventTypes.filter((e) => e !== value)
        : [...f.eventTypes, value],
    }));
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const body = {
      name: form.name,
      description: form.description,
      eventTypes: form.eventTypes,
      minSeverity: form.minSeverity,
      enabled: form.enabled,
    };
    if (editing && form.id) {
      update.mutate({ id: form.id, body }, { onSuccess: () => setForm(BLANK_FORM) });
    } else {
      create.mutate(body, { onSuccess: () => setForm(BLANK_FORM) });
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Alert rules</CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <form onSubmit={handleSubmit} className="space-y-4 rounded-lg border p-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor="rule-name">Name</Label>
              <Input
                id="rule-name"
                required
                value={form.name}
                onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
                placeholder="High-severity launches"
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="rule-sev">Minimum severity</Label>
              <select
                id="rule-sev"
                className={`${inputClass} w-full`}
                value={form.minSeverity}
                onChange={(e) =>
                  setForm((f) => ({
                    ...f,
                    minSeverity: e.target.value as FormState["minSeverity"],
                  }))
                }
              >
                {SEVERITIES.map((s) => (
                  <option key={s} value={s}>
                    {titleCase(s)}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="rule-desc">Description</Label>
            <Input
              id="rule-desc"
              value={form.description}
              onChange={(e) => setForm((f) => ({ ...f, description: e.target.value }))}
              placeholder="Notify me when…"
            />
          </div>

          <div className="space-y-2">
            <Label>Event types {form.eventTypes.length === 0 ? "(any)" : null}</Label>
            <div className="flex flex-wrap gap-2">
              {EVENT_TYPES.map((et) => {
                const active = form.eventTypes.includes(et);
                return (
                  <button key={et} type="button" onClick={() => toggleEventType(et)}>
                    <Badge variant={active ? "default" : "outline"} className="cursor-pointer">
                      {titleCase(et)}
                    </Badge>
                  </button>
                );
              })}
            </div>
          </div>

          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={form.enabled}
              onChange={(e) => setForm((f) => ({ ...f, enabled: e.target.checked }))}
            />
            Enabled
          </label>

          {submitError ? <p className="text-sm text-destructive">{submitError}</p> : null}

          <div className="flex gap-2">
            <Button type="submit" disabled={pending || !form.name}>
              {editing ? "Save changes" : "Create rule"}
            </Button>
            {editing ? (
              <Button type="button" variant="ghost" onClick={() => setForm(BLANK_FORM)}>
                Cancel
              </Button>
            ) : null}
          </div>
        </form>

        {rules.isLoading ? (
          <Skeleton className="h-24 w-full" />
        ) : rules.isError ? (
          <ErrorState message="Could not load alert rules." onRetry={() => void rules.refetch()} />
        ) : !rules.data || rules.data.length === 0 ? (
          <EmptyState title="No alert rules yet" description="Create one above to start receiving alerts." />
        ) : (
          <ul className="divide-y">
            {rules.data.map((rule) => (
              <li key={rule.id} className="flex items-center justify-between gap-3 py-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-medium">{rule.name}</span>
                    <SeverityBadge severity={rule.minSeverity} />
                    {!rule.enabled ? (
                      <Badge variant="outline" className="text-muted-foreground">
                        disabled
                      </Badge>
                    ) : null}
                  </div>
                  <p className="truncate text-xs text-muted-foreground">
                    {rule.eventTypes.length > 0
                      ? rule.eventTypes.map(titleCase).join(", ")
                      : "Any event"}
                  </p>
                </div>
                <div className="flex shrink-0 gap-1">
                  <Button
                    variant="ghost"
                    size="icon"
                    aria-label={`Edit ${rule.name}`}
                    onClick={() =>
                      setForm({
                        id: rule.id,
                        name: rule.name,
                        description: rule.description,
                        eventTypes: rule.eventTypes,
                        minSeverity: rule.minSeverity as FormState["minSeverity"],
                        enabled: rule.enabled,
                      })
                    }
                  >
                    <Pencil className="size-4" />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    aria-label={`Delete ${rule.name}`}
                    onClick={() => remove.mutate(rule.id)}
                  >
                    <Trash2 className="size-4" />
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function IngestionRunsSection() {
  const runs = useIngestionRuns(true);
  return (
    <Card>
      <CardHeader>
        <CardTitle>Ingestion runs</CardTitle>
      </CardHeader>
      <CardContent>
        {runs.isLoading ? (
          <Skeleton className="h-24 w-full" />
        ) : runs.isError ? (
          <ErrorState message="Could not load ingestion runs." onRetry={() => void runs.refetch()} />
        ) : !runs.data || runs.data.length === 0 ? (
          <EmptyState title="No ingestion runs recorded" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-xs text-muted-foreground">
                  <th className="py-2 pr-3 font-medium">Connector</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 pr-3 font-medium">Docs (ok/fail/found)</th>
                  <th className="py-2 font-medium">Started</th>
                </tr>
              </thead>
              <tbody>
                {runs.data.map((run) => (
                  <tr key={run.id} className="border-b last:border-0">
                    <td className="py-2 pr-3">{run.connector}</td>
                    <td className="py-2 pr-3">
                      <Badge variant="secondary">{run.status}</Badge>
                    </td>
                    <td className="py-2 pr-3 tabular-nums">
                      {run.docsIngested}/{run.docsFailed}/{run.docsDiscovered}
                    </td>
                    <td className="py-2 text-muted-foreground">{formatDateTime(run.startedAt)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export default function SettingsPage() {
  const user = useAuthStore((s) => s.user);
  const isAdmin = user?.role === "admin";

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeader title="Settings" description="Your profile, alert rules, and ingestion history." />

      <Card>
        <CardHeader>
          <CardTitle>Profile</CardTitle>
        </CardHeader>
        <CardContent className="space-y-1 text-sm">
          <div className="flex justify-between">
            <span className="text-muted-foreground">Name</span>
            <span>{user?.fullName || "—"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">Email</span>
            <span>{user?.email}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">Role</span>
            <span className="capitalize">{user?.role.replace(/_/g, " ")}</span>
          </div>
        </CardContent>
      </Card>

      <AlertRulesSection />

      {isAdmin ? <IngestionRunsSection /> : null}
    </div>
  );
}
