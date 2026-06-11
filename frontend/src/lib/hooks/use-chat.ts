import { useCallback } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { apiFetch } from "@/lib/api";
import { streamChat } from "@/lib/sse";
import type { SessionDetail, SessionSummary } from "@/lib/types";
import { useChatStore } from "@/stores/chat-store";

/** All chat sessions for the caller, newest first (§7.5). */
export function useSessions() {
  return useQuery({
    queryKey: ["chat", "sessions"],
    queryFn: () => apiFetch<SessionSummary[]>("/chat/sessions"),
  });
}

/** A session with its persisted messages + resolved citations. */
export function useSession(sessionId: string | null) {
  return useQuery({
    queryKey: ["chat", "session", sessionId],
    queryFn: () => apiFetch<SessionDetail>(`/chat/sessions/${sessionId}`),
    enabled: Boolean(sessionId),
  });
}

export function useCreateSession() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (title?: string) =>
      apiFetch<SessionSummary>("/chat/sessions", { method: "POST", json: { title: title ?? null } }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["chat", "sessions"] }),
  });
}

/**
 * Returns a stable `send(sessionId, content)` that drives the SSE stream into the
 * chat-store, then (in `finally`) refetches the persisted session + session list
 * and clears the store — so the streamed bubble hands off to the durable history.
 * Uses `getState()` (not a store subscription) so callers don't re-render per token.
 */
export function useChatStream() {
  const queryClient = useQueryClient();
  return useCallback(
    async (sessionId: string, content: string) => {
      const store = useChatStore.getState();
      store.start();
      try {
        for await (const ev of streamChat(sessionId, content)) {
          const s = useChatStore.getState();
          if (ev.event === "token") s.appendToken(ev.data.delta);
          else if (ev.event === "citation") s.addCitation(ev.data);
          else if (ev.event === "node") s.setStatus(ev.data.node);
          else if (ev.event === "done") s.finish(ev.data.verificationStatus);
          else if (ev.event === "error")
            s.fail(ev.data.error?.message ?? "The assistant hit an error.");
        }
      } catch (err) {
        useChatStore.getState().fail(err instanceof Error ? err.message : "Streaming failed.");
      } finally {
        await queryClient.invalidateQueries({ queryKey: ["chat", "session", sessionId] });
        await queryClient.invalidateQueries({ queryKey: ["chat", "sessions"] });
        useChatStore.getState().reset();
      }
    },
    [queryClient],
  );
}
