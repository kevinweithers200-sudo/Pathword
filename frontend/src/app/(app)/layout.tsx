"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";

import { useAuthStore } from "@/stores/auth-store";
import { AppShell } from "@/components/layout/app-shell";

/**
 * Authenticated route-group shell.
 *
 * UX-only guard (§13.2.2): redirects to /login when no access token is present
 * in the in-memory auth-store. This is presentation-layer only — the backend
 * remains the enforcement point (every protected request needs the bearer
 * token and the API returns 401/403 regardless of what the UI renders).
 *
 * Because the access token is memory-only (§8.6), a hard reload lands here
 * unauthenticated and bounces to /login. Phase 6 adds the silent
 * `POST /auth/refresh` on mount to rehydrate the session before redirecting.
 */
export default function AppLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const router = useRouter();
  const accessToken = useAuthStore((s) => s.accessToken);

  useEffect(() => {
    if (!accessToken) {
      router.replace("/login");
    }
  }, [accessToken, router]);

  if (!accessToken) {
    // All authed routes inherit this layout, so this placeholder is shown
    // briefly on any unauthenticated visit before the redirect fires.
    return (
      <div className="flex min-h-screen items-center justify-center text-sm text-muted-foreground">
        Loading…
      </div>
    );
  }

  return <AppShell>{children}</AppShell>;
}
