import type { CitationDetail } from "@/lib/types";

/**
 * Render assistant text with inline `[n]` citation markers replaced by clickable
 * chips (§11 chat). A marker with no resolved citation renders as plain text.
 */
export function AnswerText({
  content,
  citations,
  onCite,
}: {
  content: string;
  citations: CitationDetail[];
  onCite: (citation: CitationDetail) => void;
}) {
  const byIndex = new Map(citations.map((c) => [c.index, c]));
  const parts = content.split(/(\[\d+\])/g);
  return (
    <span className="whitespace-pre-wrap leading-relaxed">
      {parts.map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (match) {
          const citation = byIndex.get(Number(match[1]));
          if (citation) {
            return (
              <button
                key={i}
                type="button"
                onClick={() => onCite(citation)}
                className="mx-0.5 inline-flex items-center rounded bg-primary/15 px-1 align-baseline text-xs font-medium text-primary hover:bg-primary/25"
                aria-label={`Source ${citation.index}: ${citation.title}`}
              >
                {citation.index}
              </button>
            );
          }
        }
        return <span key={i}>{part}</span>;
      })}
    </span>
  );
}
