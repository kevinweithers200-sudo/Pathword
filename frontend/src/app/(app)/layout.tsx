"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

import { restoreSession } from "@/lib/api";
import { useAuthStore } from "@/stores/auth-store";
import { AppShell } from "@/components/layout/app-shell";

/**
 * Authenticated route-group shell.
 *
 * UX-only guard (§13.2.2): the backend remains the enforcement point. On mount,
 * if the in-memory access token is absent (e.g. a hard reload — the token is
 * memory-only per §8.6), attempt ONE silent `POST /auth/refresh` via the HttpOnly
 * `pathword_refresh` cookie ({@link restoreSession}). If it succeeds the session
 * is rehydrated; if not, redirect to /login. While the silent refresh is in
 * flight a loading placeholder is shown rather than bouncing immediately.
 */
export default function AppLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const router = useRouter();
  const accessToken = useAuthStore((s) => s.accessToken);
  // `true` until the one-shot silent-refresh attempt resolves (only runs when
  // there is no token yet, e.g. immediately after a hard reload).
  const [restoring, setRestoring] = useState(!accessToken);

  useEffect(() => {
    if (accessToken) {
      setRestoring(false);
      return;
    }
    let cancelled = false;
    void (async () => {
      const ok = await restoreSession();
      if (cancelled) return;
      setRestoring(false);
      if (!ok) {
        router.replace("/login");
      }
    })();
    return () => {
      cancelled = true;
    };
    // Run once on mount; `accessToken` becoming set re-runs the early return above.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!accessToken) {
    return (
      <div className="flex min-h-screen items-center justify-center text-sm text-muted-foreground">
        {restoring ? "Restoring your session…" : "Redirecting to sign in…"}
      </div>
    );
  }

  return <AppShell>{children}</AppShell>;
}
