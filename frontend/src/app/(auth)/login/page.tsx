"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

import { ApiClientError, getCurrentUser, login } from "@/lib/api";
import { useAuthStore } from "@/stores/auth-store";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export default function LoginPage() {
  const router = useRouter();
  const setSession = useAuthStore((s) => s.setSession);

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      // 1. Exchange credentials for the token pair (§8.6 direct browser call).
      const tokens = await login(email, password);
      // 2. Seed the access token so getCurrentUser() carries the bearer header.
      setSession({
        user: { id: "", email, fullName: "", role: "" },
        accessToken: tokens.accessToken,
        refreshToken: tokens.refreshToken,
      });
      // 3. Resolve the full profile, then store the real session.
      const me = await getCurrentUser();
      setSession({
        user: {
          id: me.id,
          email: me.email,
          fullName: me.fullName,
          role: me.role,
        },
        accessToken: tokens.accessToken,
        refreshToken: tokens.refreshToken,
      });
      router.push("/dashboard");
    } catch (err) {
      // Roll back any partial session and surface the backend message.
      useAuthStore.getState().clearSession();
      if (err instanceof ApiClientError) {
        setError(err.message);
      } else {
        setError("Unable to reach the server. Please try again.");
      }
      setSubmitting(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-background p-4">
      <Card className="w-full max-w-sm">
        <CardHeader>
          <CardTitle className="text-xl">Sign in to Pathword</CardTitle>
          <CardDescription>
            Competitive market intelligence console
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} className="flex flex-col gap-4">
            <div className="flex flex-col gap-2">
              <Label htmlFor="email">Email</Label>
              <Input
                id="email"
                name="email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="analyst@pathword.local"
              />
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="password">Password</Label>
              <Input
                id="password"
                name="password"
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>
            {error ? (
              <p role="alert" className="text-sm text-destructive">
                {error}
              </p>
            ) : null}
            <Button type="submit" disabled={submitting} className="w-full">
              {submitting ? "Signing in…" : "Sign in"}
            </Button>
          </form>
        </CardContent>
      </Card>
    </main>
  );
}
