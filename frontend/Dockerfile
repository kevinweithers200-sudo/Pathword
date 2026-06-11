# =============================================================================
# pathword-frontend image (§3.5.3) — multi-stage Next.js standalone build.
# Build context is the REPO ROOT (compose: context: ..), so all source paths
# are prefixed with frontend/.
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1 — deps: install locked dependencies with pnpm (via corepack).
# -----------------------------------------------------------------------------
FROM node:22-alpine AS deps
WORKDIR /app

# corepack ships with Node 22; the pnpm version is pinned by the
# packageManager field in frontend/package.json.
RUN corepack enable

# Copy only the manifests first so the install layer caches across source edits.
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
# pnpm 11 gates first-seen native build scripts (sharp, unrs-resolver) behind an
# interactive approval and exits non-zero in CI even when they are listed in
# pnpm-workspace.yaml `onlyBuiltDependencies`. In a fresh container there is no
# cached approval state, so we explicitly allow these (already-vetted) builds to
# run — they are the legitimate native binaries pnpm-workspace.yaml opts into.
RUN pnpm install --frozen-lockfile --config.dangerouslyAllowAllBuilds=true

# -----------------------------------------------------------------------------
# Stage 2 — builder: compile the Next.js standalone bundle.
# NEXT_PUBLIC_API_BASE_URL is baked into the client bundle at build time
# (§3.5.3); it defaults to the browser-side localhost backend.
# -----------------------------------------------------------------------------
FROM node:22-alpine AS builder
WORKDIR /app
RUN corepack enable

ARG NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1
ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL}
ENV NEXT_TELEMETRY_DISABLED=1

COPY --from=deps /app/node_modules ./node_modules
COPY frontend/ ./

RUN pnpm build

# -----------------------------------------------------------------------------
# Stage 3 — runner: minimal runtime serving the standalone server.
# -----------------------------------------------------------------------------
FROM node:22-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1
ENV PORT=3000
ENV HOSTNAME=0.0.0.0

# Run as the built-in non-root `node` user (§13.6 container hygiene).
# next.config.ts `output: "standalone"` emits a self-contained server bundle:
#   .next/standalone holds server.js + a trimmed node_modules,
#   .next/static and public/ are copied alongside it.
COPY --from=builder --chown=node:node /app/.next/standalone ./
COPY --from=builder --chown=node:node /app/.next/static ./.next/static
COPY --from=builder --chown=node:node /app/public ./public

USER node

EXPOSE 3000

CMD ["node", "server.js"]
