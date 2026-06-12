"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Bell,
  Building2,
  FileText,
  LayoutDashboard,
  LogOut,
  MessageSquare,
  Newspaper,
  Settings,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";

import { cn } from "@/lib/utils";
import { logout } from "@/lib/api";
import { useAuthStore } from "@/stores/auth-store";
import { useUnreadAlertCount } from "@/lib/hooks/use-alerts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

interface NavItem {
  href: string;
  label: string;
  icon: LucideIcon;
}

/** Primary navigation (§11). Role-aware landing/gating is layered on in P5.11. */
const NAV_ITEMS: NavItem[] = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/feed", label: "Feed", icon: Newspaper },
  { href: "/trends", label: "Trends", icon: TrendingUp },
  { href: "/competitors", label: "Competitors", icon: Building2 },
  { href: "/briefings", label: "Briefings", icon: FileText },
  { href: "/alerts", label: "Alerts", icon: Bell },
  { href: "/chat", label: "Chat", icon: MessageSquare },
  { href: "/settings", label: "Settings", icon: Settings },
];

function isActive(pathname: string, href: string): boolean {
  return pathname === href || pathname.startsWith(`${href}/`);
}

/**
 * The authenticated app chrome: a fixed left nav rail + a top bar carrying the
 * signed-in identity and sign-out. Every `(app)` route renders inside it.
 */
export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const user = useAuthStore((s) => s.user);
  const unread = useUnreadAlertCount();
  const unreadCount = unread.data?.count ?? 0;

  async function handleSignOut() {
    // Revoke server-side (denylist tokens + clear the refresh cookie, §13.1),
    // then clear the in-memory store; `logout` never throws.
    await logout();
    router.replace("/login");
  }

  return (
    <div className="flex min-h-screen">
      <aside className="hidden w-60 shrink-0 flex-col border-r bg-card md:flex">
        <div className="flex h-14 items-center gap-2 border-b px-5">
          <span className="text-lg font-semibold tracking-tight">Pathword</span>
        </div>
        <nav className="flex flex-1 flex-col gap-1 p-3">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              // Stable accessible name: the unread badge below must not leak into the
              // link's name (e.g. "Alerts8") — keep it exactly the label.
              aria-label={label}
              className={cn(
                "flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors",
                isActive(pathname, href)
                  ? "bg-secondary text-secondary-foreground"
                  : "text-muted-foreground hover:bg-accent hover:text-accent-foreground",
              )}
            >
              <Icon className="size-4 shrink-0" />
              <span className="flex-1">{label}</span>
              {href === "/alerts" && unreadCount > 0 ? (
                <Badge variant="destructive" className="h-5 min-w-5 px-1.5 text-[10px]">
                  {unreadCount}
                </Badge>
              ) : null}
            </Link>
          ))}
        </nav>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between border-b bg-background/80 px-6 backdrop-blur">
          <div className="text-sm text-muted-foreground md:hidden">Pathword</div>
          <div className="ml-auto flex items-center gap-4">
            {user ? (
              <div className="text-right leading-tight">
                <div className="text-sm font-medium">{user.fullName || user.email}</div>
                <div className="text-xs capitalize text-muted-foreground">
                  {user.role.replace(/_/g, " ")}
                </div>
              </div>
            ) : null}
            <Button variant="ghost" size="sm" onClick={handleSignOut} aria-label="Sign out">
              <LogOut className="size-4" />
              <span className="hidden sm:inline">Sign out</span>
            </Button>
          </div>
        </header>

        <main className="min-w-0 flex-1 overflow-y-auto p-6">{children}</main>
      </div>
    </div>
  );
}
