import { expect, test, type Page } from "@playwright/test";

/**
 * Phase-5 smoke suite (§12.4 / P5.12). Drives the production build against the
 * live compose backend. Covers the data-backed flows (login + role landing, feed
 * filter, document detail, competitor profile, chat streaming + citations,
 * settings RBAC) and that the intelligence routes render without error.
 *
 * The auth session is in-memory only (§8.6), so a hard reload lands
 * unauthenticated — tests navigate via the in-app nav (client-side routing),
 * never `page.goto` after login, to keep the session alive.
 *
 * Note: deeper trends/alerts/briefings assertions await the generative pipeline
 * being populated (those tables are empty in the demo DB), so those routes are
 * smoke-checked for a clean render only.
 */

const PASSWORD = "Pathword!Demo1";
const USERS = {
  analyst: "analyst@pathword.local",
  exec: "exec@pathword.local",
  admin: "admin@pathword.local",
} as const;

async function login(page: Page, who: keyof typeof USERS) {
  await page.goto("/login");
  await page.getByLabel("Email").fill(USERS[who]);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: /sign in/i }).click();
  // Land on an authed route (the nav rail confirms the session took).
  await expect(page.getByRole("link", { name: "Dashboard" })).toBeVisible();
}

/** Client-side navigate via the nav rail (preserves the in-memory session). */
async function navTo(page: Page, label: string) {
  await page.getByRole("link", { name: label, exact: true }).click();
}

test("analyst lands on the dashboard with KPI cards", async ({ page }) => {
  await login(page, "analyst");
  await expect(page).toHaveURL(/\/dashboard$/);
  await expect(page.getByText("Open alerts", { exact: true })).toBeVisible();
  await expect(page.getByText("Active trends", { exact: true })).toBeVisible();
});

test("executive lands on the briefing", async ({ page }) => {
  await login(page, "exec");
  await expect(page).toHaveURL(/\/briefings$/);
});

test("feed docType filter shows exactly 15 earnings calls", async ({ page }) => {
  await login(page, "analyst");
  await navTo(page, "Feed");
  await expect(page).toHaveURL(/\/feed$/);
  await page.getByRole("button", { name: "Earnings Call" }).click();
  await expect(page.locator('a[href^="/documents/"]')).toHaveCount(15);
});

test("document detail renders markdown body, synthetic badge, and tabs", async ({ page }) => {
  await login(page, "analyst");
  await navTo(page, "Feed");
  await page.getByRole("button", { name: "Product Launch" }).click();
  await page.locator('a[href^="/documents/"]').first().click();
  await expect(page).toHaveURL(/\/documents\//);
  await expect(page.getByText("synthetic").first()).toBeVisible();
  await expect(page.getByRole("button", { name: /Entities/ })).toBeVisible();
  await expect(page.getByRole("button", { name: /Topics/ })).toBeVisible();
  await expect(page.getByRole("button", { name: /Events/ })).toBeVisible();
});

test("competitor profile shows the timeline and topic mix", async ({ page }) => {
  await login(page, "analyst");
  await navTo(page, "Competitors");
  await page.locator('a[href^="/competitors/"]').first().click();
  await expect(page).toHaveURL(/\/competitors\/[0-9a-f-]+$/);
  await expect(page.getByText("Event timeline")).toBeVisible();
  await expect(page.getByText("Topic mix")).toBeVisible();
});

test("chat streams an answer with a clickable citation", async ({ page }) => {
  test.setTimeout(120_000);
  await login(page, "analyst");
  await navTo(page, "Chat");
  await page.getByPlaceholder(/Ask about/).fill("What has Marqeta launched recently?");
  await page.getByRole("button", { name: "Send" }).click();
  // The assistant turn completes with at least one resolved citation source button.
  const citation = page.locator('button:has-text("[1]")').first();
  await expect(citation).toBeVisible({ timeout: 90_000 });
  // Clicking it opens the source panel linking to the cited document.
  await citation.click();
  await expect(page.getByRole("link", { name: /Open document/ })).toBeVisible();
});

test("admin sees the ingestion-runs panel in settings", async ({ page }) => {
  await login(page, "admin");
  await navTo(page, "Settings");
  await expect(page.getByRole("heading", { name: "Alert rules" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Ingestion runs" })).toBeVisible();
});

test("analyst does not see the ingestion-runs panel", async ({ page }) => {
  await login(page, "analyst");
  await navTo(page, "Settings");
  await expect(page.getByRole("heading", { name: "Alert rules" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Ingestion runs" })).toHaveCount(0);
});

for (const route of ["Trends", "Alerts", "Briefings"] as const) {
  test(`${route} route renders without error`, async ({ page }) => {
    await login(page, "analyst");
    await navTo(page, route);
    await expect(page.locator("h1").first()).toBeVisible();
  });
}
