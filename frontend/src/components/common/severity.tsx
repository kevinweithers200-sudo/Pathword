import { Badge } from "@/components/ui/badge";
import { titleCase } from "@/lib/format";

/** Severity → token-tinted classes (§8.7 critical/high/medium/low). */
const SEVERITY_CLASS: Record<string, string> = {
  critical: "bg-critical/15 text-critical border-critical/40",
  high: "bg-high/15 text-high border-high/40",
  medium: "bg-medium/15 text-medium border-medium/40",
  low: "bg-low/15 text-low border-low/40",
};

/** A colored severity chip used by alerts + alert rules. */
export function SeverityBadge({ severity }: { severity: string }) {
  return (
    <Badge variant="outline" className={SEVERITY_CLASS[severity] ?? ""}>
      {titleCase(severity)}
    </Badge>
  );
}
