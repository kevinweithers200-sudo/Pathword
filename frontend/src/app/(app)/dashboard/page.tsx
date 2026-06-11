"use client";

import { useAuthStore } from "@/stores/auth-store";

/**
 * /dashboard stub (P1.9). The full dashboard — KPI cards, briefing teaser,
 * event timeline, topic sparklines (§11) — arrives in a later phase.
 */
export default function DashboardPage() {
  const user = useAuthStore((s) => s.user);

  // h1 greets by role so the analyst sees "Welcome, analyst" (P1.9 demo check);
  // the subtitle carries the human name/email for a friendlier display.
  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-2 p-8">
      <h1 className="text-2xl font-semibold">
        Welcome, {user?.role ?? "guest"}
      </h1>
      <p className="text-muted-foreground">
        Signed in as {user?.fullName || user?.email || "unknown user"}
      </p>
    </main>
  );
}
