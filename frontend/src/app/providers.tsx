"use client";

import { QueryClientProvider } from "@tanstack/react-query";
import { ThemeProvider } from "next-themes";
import { queryClient } from "@/lib/queryClient";

/** App-wide client providers, mounted in the root layout (§11):
 *  ThemeProvider (dark default; light toggle wired via ui-store in a later
 *  phase) + TanStack Query v5 QueryClientProvider. */
export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <ThemeProvider attribute="class" defaultTheme="dark" enableSystem={false}>
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    </ThemeProvider>
  );
}
