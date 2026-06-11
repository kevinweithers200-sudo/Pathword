import Link from "next/link";
import { X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { formatDate } from "@/lib/format";
import type { CitationDetail } from "@/lib/types";

/** Slide-over showing one cited source's excerpt + a link to the document (§11 chat). */
export function SourcePanel({
  citation,
  onClose,
}: {
  citation: CitationDetail;
  onClose: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="absolute inset-0 bg-black/50" onClick={onClose} aria-hidden />
      <aside className="relative z-10 flex h-full w-full max-w-md flex-col border-l bg-card shadow-xl">
        <div className="flex items-center justify-between border-b p-4">
          <div className="flex items-center gap-2">
            <span className="inline-flex size-5 items-center justify-center rounded bg-primary/15 text-xs font-medium text-primary">
              {citation.index}
            </span>
            <h2 className="font-semibold">Source</h2>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close">
            <X className="size-4" />
          </Button>
        </div>
        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          <h3 className="font-medium leading-snug">{citation.title}</h3>
          {citation.publishedAt ? (
            <p className="text-xs text-muted-foreground">{formatDate(citation.publishedAt)}</p>
          ) : null}
          <blockquote className="border-l-2 pl-3 text-sm text-muted-foreground">
            {citation.excerpt}
          </blockquote>
          <Link
            href={`/documents/${citation.documentId}`}
            className="inline-block text-sm text-primary hover:underline"
          >
            Open document →
          </Link>
        </div>
      </aside>
    </div>
  );
}
