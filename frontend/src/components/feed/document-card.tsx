import Link from "next/link";

import { Badge } from "@/components/ui/badge";
import { formatDate, titleCase } from "@/lib/format";
import type { DocumentListItem } from "@/lib/types";

/** One document row in the feed — links to the detail page (§11 feed). */
export function DocumentCard({ doc }: { doc: DocumentListItem }) {
  return (
    <Link
      href={`/documents/${doc.id}`}
      className="block rounded-xl border bg-card p-4 transition-colors hover:border-primary/50"
    >
      <div className="flex items-start justify-between gap-3">
        <h3 className="font-medium leading-snug">{doc.title}</h3>
        <Badge variant="secondary" className="shrink-0">
          {titleCase(doc.docType)}
        </Badge>
      </div>
      {doc.summary ? (
        <p className="mt-1.5 line-clamp-2 text-sm text-muted-foreground">{doc.summary}</p>
      ) : null}
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
        {doc.competitorName ? (
          <span className="font-medium text-foreground">{doc.competitorName}</span>
        ) : null}
        <span>{doc.sourceName}</span>
        <span>{formatDate(doc.publishedAt)}</span>
        {doc.isSynthetic ? (
          <Badge variant="outline" className="text-[10px]">
            synthetic
          </Badge>
        ) : null}
      </div>
    </Link>
  );
}
