import { API_BASE_URL, ApiClientError } from "@/lib/api";
import type { CitationDetail } from "@/lib/types";
import { useAuthStore } from "@/stores/auth-store";

/**
 * Chat SSE transport (§7.5.2 / §8 chat). We POST the message and read the SSE
 * stream over `fetch` rather than `EventSource` because EventSource cannot send
 * the `Authorization` header — the browser calls the backend directly with the
 * bearer token (§8.6). Frames are `id:`/`event:`/`data:` blocks separated by a
 * blank line; `data:` is compact JSON.
 */

/** One decoded SSE frame from the chat stream (discriminated on `event`). */
export type ChatStreamEvent =
  | { event: "node"; data: { node: string } }
  | { event: "token"; data: { delta: string } }
  | { event: "restart"; data: { reason?: string } }
  | { event: "citation"; data: CitationDetail }
  | { event: "usage"; data: Record<string, unknown> }
  | {
      event: "done";
      data: {
        messageId: string | null;
        sessionId: string;
        finishReason: string;
        verificationStatus: string;
        suggestedQuestions: string[];
      };
    }
  | { event: "error"; data: { error?: { code?: string; message?: string } } };

function parseFrame(raw: string): ChatStreamEvent | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of raw.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    // `id:` and comment lines are ignored.
  }
  if (dataLines.length === 0) return null;
  try {
    const data = JSON.parse(dataLines.join("\n"));
    return { event, data } as ChatStreamEvent;
  } catch {
    return null;
  }
}

/**
 * Send a message to a session and yield each SSE frame as it arrives.
 * Throws `ApiClientError` if the POST itself fails (non-2xx / no body).
 */
export async function* streamChat(
  sessionId: string,
  content: string,
  signal?: AbortSignal,
): AsyncGenerator<ChatStreamEvent> {
  const token = useAuthStore.getState().accessToken;
  const response = await fetch(`${API_BASE_URL}/chat/sessions/${sessionId}/messages`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ content }),
    signal,
  });

  if (!response.ok || !response.body) {
    let code = "STREAM_FAILED";
    let message = `Chat request failed with status ${response.status}`;
    try {
      const body = await response.json();
      code = body?.error?.code ?? code;
      message = body?.error?.message ?? message;
    } catch {
      // keep defaults
    }
    throw new ApiClientError(response.status, code, message, null);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const parsed = parseFrame(frame);
      if (parsed) yield parsed;
    }
  }
}
