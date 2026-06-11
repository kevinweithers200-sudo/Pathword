import { QueryClient } from "@tanstack/react-query";

/**
 * Singleton QueryClient (§8.4 defaults).
 *
 * staleTime 30s / gcTime 5m / retry 1 / refetchOnWindowFocus true —
 * a monitoring tool should be fresh when the analyst returns (§8.4).
 */
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      gcTime: 5 * 60_000,
      retry: 1,
      refetchOnWindowFocus: true,
    },
  },
});
