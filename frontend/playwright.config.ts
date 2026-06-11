import { defineConfig, devices } from "@playwright/test";

/**
 * Playwright E2E config (§12.4 / P5.12). Runs the production Next build on port
 * 3100 (the compose frontend owns 3000) and drives it against the live backend at
 * NEXT_PUBLIC_API_BASE_URL (baked at build time to http://localhost:8000/api/v1).
 *
 * The suite is serial (workers: 1) because tests mutate shared backend state
 * (alert-rule create/delete, alert acknowledge) and assert on counts.
 */
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 90_000,
  expect: { timeout: 20_000 },
  reporter: [["list"]],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3100",
    trace: "on-first-retry",
    actionTimeout: 15_000,
  },
  webServer: {
    command: "pnpm exec next start --port 3100",
    url: "http://localhost:3100/login",
    timeout: 120_000,
    reuseExistingServer: true,
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
