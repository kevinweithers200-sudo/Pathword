"use client";

import { useEffect, useRef, useState } from "react";
import { Loader2, MessageSquarePlus, Send } from "lucide-react";

import { AnswerText } from "@/components/chat/answer-text";
import { SourcePanel } from "@/components/chat/source-panel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { formatRelativeTime } from "@/lib/format";
import { useChatStream, useCreateSession, useSession, useSessions } from "@/lib/hooks/use-chat";
import type { CitationDetail, MessageDetail } from "@/lib/types";
import { useChatStore } from "@/stores/chat-store";

function isUnverified(verification: unknown): boolean {
  if (!verification || typeof verification !== "object") return false;
  const status = (verification as Record<string, unknown>).status;
  return typeof status === "string" && status !== "verified";
}

function UserBubble({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[80%] rounded-xl rounded-br-sm bg-primary px-3.5 py-2 text-sm text-primary-foreground">
        {content}
      </div>
    </div>
  );
}

function AssistantBubble({
  content,
  citations,
  unverified,
  onCite,
}: {
  content: string;
  citations: CitationDetail[];
  unverified?: boolean;
  onCite: (c: CitationDetail) => void;
}) {
  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] rounded-xl rounded-bl-sm border bg-card px-3.5 py-2 text-sm">
        {unverified ? (
          <Badge variant="outline" className="mb-1.5 border-medium/40 bg-medium/15 text-medium">
            unverified
          </Badge>
        ) : null}
        <AnswerText content={content} citations={citations} onCite={onCite} />
        {citations.length > 0 ? (
          <div className="mt-2 flex flex-wrap gap-1 border-t pt-2">
            {citations.map((c) => (
              <button
                key={c.index}
                type="button"
                onClick={() => onCite(c)}
                className="truncate rounded bg-secondary px-1.5 py-0.5 text-[10px] text-muted-foreground hover:text-foreground"
              >
                [{c.index}] {c.title}
              </button>
            ))}
          </div>
        ) : null}
      </div>
    </div>
  );
}

export default function ChatPage() {
  const sessions = useSessions();
  const [activeId, setActiveId] = useState<string | null>(null);
  const session = useSession(activeId);
  const createSession = useCreateSession();
  const send = useChatStream();

  const [input, setInput] = useState("");
  const [pendingQ, setPendingQ] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<CitationDetail | null>(null);

  const isStreaming = useChatStore((s) => s.isStreaming);
  const streamContent = useChatStore((s) => s.content);
  const streamCitations = useChatStore((s) => s.citations);
  const streamStatus = useChatStore((s) => s.status);
  const streamError = useChatStore((s) => s.error);

  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [session.data?.messages, streamContent, pendingQ]);

  const persisted: MessageDetail[] = (session.data?.messages ?? []).filter(
    (m) => m.role === "user" || m.role === "assistant",
  );
  const busy = isStreaming || pendingQ !== null;

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    const q = input.trim();
    if (!q || busy) return;
    let sid = activeId;
    if (!sid) {
      const created = await createSession.mutateAsync(undefined);
      sid = created.id;
      setActiveId(sid);
    }
    setInput("");
    setPendingQ(q);
    await send(sid, q);
    setPendingQ(null);
  }

  return (
    <div className="flex h-[calc(100vh-6.5rem)] gap-4">
      {/* Session sidebar */}
      <aside className="hidden w-60 shrink-0 flex-col rounded-xl border bg-card md:flex">
        <div className="p-3">
          <Button
            variant="outline"
            className="w-full justify-start"
            onClick={() => {
              setActiveId(null);
              useChatStore.getState().reset();
              setPendingQ(null);
            }}
          >
            <MessageSquarePlus className="size-4" />
            New chat
          </Button>
        </div>
        <div className="flex-1 overflow-y-auto px-2 pb-2">
          {(sessions.data ?? []).map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => setActiveId(s.id)}
              className={cn(
                "mb-1 w-full rounded-md px-3 py-2 text-left text-sm transition-colors",
                activeId === s.id
                  ? "bg-secondary"
                  : "text-muted-foreground hover:bg-accent hover:text-accent-foreground",
              )}
            >
              <div className="truncate font-medium">{s.title}</div>
              <div className="text-xs text-muted-foreground">
                {s.messageCount} msgs · {formatRelativeTime(s.updatedAt)}
              </div>
            </button>
          ))}
        </div>
      </aside>

      {/* Thread + composer */}
      <div className="flex min-w-0 flex-1 flex-col rounded-xl border bg-background">
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {persisted.length === 0 && !busy ? (
            <div className="flex h-full items-center justify-center text-center text-sm text-muted-foreground">
              Ask a question about the competitive landscape — answers cite their sources.
            </div>
          ) : (
            persisted.map((m) =>
              m.role === "user" ? (
                <UserBubble key={m.id} content={m.content} />
              ) : (
                <AssistantBubble
                  key={m.id}
                  content={m.content}
                  citations={m.citations ?? []}
                  unverified={isUnverified(m.verification)}
                  onCite={setActiveCitation}
                />
              ),
            )
          )}

          {pendingQ ? <UserBubble content={pendingQ} /> : null}

          {busy ? (
            streamContent ? (
              <AssistantBubble
                content={streamContent}
                citations={streamCitations}
                onCite={setActiveCitation}
              />
            ) : (
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <Loader2 className="size-4 animate-spin" />
                {streamStatus ? `${streamStatus.replace(/_/g, " ")}…` : "Thinking…"}
              </div>
            )
          ) : null}

          {streamError ? <p className="text-sm text-destructive">{streamError}</p> : null}
          <div ref={endRef} />
        </div>

        <form onSubmit={handleSend} className="flex items-center gap-2 border-t p-3">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about competitors, trends, launches…"
            className="h-10 flex-1 rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            disabled={busy}
          />
          <Button type="submit" size="icon" disabled={busy || !input.trim()} aria-label="Send">
            {busy ? <Loader2 className="size-4 animate-spin" /> : <Send className="size-4" />}
          </Button>
        </form>
      </div>

      {activeCitation ? (
        <SourcePanel citation={activeCitation} onClose={() => setActiveCitation(null)} />
      ) : null}
    </div>
  );
}
