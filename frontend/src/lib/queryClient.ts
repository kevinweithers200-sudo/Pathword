import { QueryClient } from "@tanstack/react-query";

/**
 * Singleton QueryClient (§8.4 defaults).
 *
 * staleTime 30s / gcTime 5m / retry 1. `refetchOnWindowFocus` is disabled here
 * for the MVP login scaffold to avoid surprise refetches while iterating; §8.4
 * sets it to `true` for the monitoring surfaces — individual queries opt into
 * focus refetching as those surfaces land.
 */
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      gcTime: 5 * 60_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});
