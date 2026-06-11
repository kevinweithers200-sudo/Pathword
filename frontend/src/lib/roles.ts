/**
 * Role-based behavior (§13.2 / P5.11). The backend remains the enforcement point;
 * these helpers only shape the default UX (where a role lands, what panels show).
 */

/** The route a freshly-authenticated user lands on, by role (§11 nav). */
export function landingPathForRole(role: string | undefined): string {
  if (role === "executive") return "/briefings";
  // analyst / product_manager / admin all start on the operational dashboard.
  return "/dashboard";
}
