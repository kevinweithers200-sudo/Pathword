import { create } from "zustand";

import type { CitationDetail } from "@/lib/types";

/**
 * Active chat-stream state (§8 chat risk note: the SSE stream is held here in
 * Zustand, NOT in TanStack Query — streams aren't cacheable queries). Session
 * list/history stay in TanStack Query; this store holds only the in-flight turn.
 */
interface ChatStreamState {
  isStreaming: boolean;
  content: string;
  citations: CitationDetail[];
  status: string | null;
  verificationStatus: string | null;
  error: string | null;
  start: () => void;
  appendToken: (delta: string) => void;
  addCitation: (citation: CitationDetail) => void;
  setStatus: (node: string) => void;
  finish: (verificationStatus: string) => void;
  fail: (message: string) => void;
  reset: () => void;
}

const IDLE = {
  isStreaming: false,
  content: "",
  citations: [] as CitationDetail[],
  status: null,
  verificationStatus: null,
  error: null,
};

export const useChatStore = create<ChatStreamState>((set) => ({
  ...IDLE,
  start: () => set({ ...IDLE, isStreaming: true }),
  appendToken: (delta) => set((s) => ({ content: s.content + delta })),
  addCitation: (citation) =>
    set((s) =>
      s.citations.some((c) => c.index === citation.index)
        ? {}
        : { citations: [...s.citations, citation] },
    ),
  setStatus: (status) => set({ status }),
  finish: (verificationStatus) => set({ isStreaming: false, status: null, verificationStatus }),
  fail: (message) => set({ isStreaming: false, status: null, error: message }),
  reset: () => set({ ...IDLE }),
}));
