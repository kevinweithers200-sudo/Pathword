import {
  Building2,
  DollarSign,
  Gavel,
  Globe,
  Handshake,
  Rocket,
  ScrollText,
  Sparkles,
  UserCog,
  Zap,
  type LucideIcon,
} from "lucide-react";

/** Map an event_type enum value to a glyph (§11 event timeline). */
const EVENT_ICONS: Record<string, LucideIcon> = {
  product_launch: Rocket,
  acquisition: Building2,
  partnership: Handshake,
  charter_approval: ScrollText,
  ai_announcement: Sparkles,
  funding: DollarSign,
  regulatory_action: Gavel,
  executive_change: UserCog,
  market_entry: Globe,
};

/** The icon for an event type (falls back to a generic glyph). */
export function eventTypeIcon(eventType: string): LucideIcon {
  return EVENT_ICONS[eventType] ?? Zap;
}
