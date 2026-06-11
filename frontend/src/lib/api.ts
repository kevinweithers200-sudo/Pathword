import { useAuthStore } from "@/stores/auth-store";

/**
 * Typed fetch wrapper (§8.6).
 *
 * The browser calls the backend DIRECTLY at NEXT_PUBLIC_API_BASE_URL — no BFF
 * proxy, no Next.js rewrites, no route handlers. The bearer access token is
 * pulled from the in-memory auth-store on each request.
 *
 * On a 401 the wrapper transparently runs `POST /auth/refresh` once (single-
 * flighted across concurrent requests), updates the store, and replays the
 * original request; if refresh fails the session is cleared (logout). The
 * refresh token lives in memory for the MVP (§8.6) — Phase 6 moves it to an
 * HttpOnly cookie + silent refresh on mount, at which point only the transport
 * here changes, not this retry shape.
 */

// Strip any accidental trailing slash so path concatenation is always clean.
export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000/api/v1"
).replace(/\/$/, "");

/** Backend error envelope (§7 API Design): `{ error: { code, message } }`. */
export interface ApiErrorBody {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

/** Thrown on any non-2xx response; carries the parsed backend envelope. */
export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly body: ApiErrorBody | null;

  constructor(status: number, code: string, message: string, body: ApiErrorBody | null) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.body = body;
  }
}

interface RequestOptions extends Omit<RequestInit, "body"> {
  /** JSON-serializable request body (camelCase passthrough). */
  json?: unknown;
  /**
   * Explicit bearer token. When provided, overrides the access token that
   * would otherwise be read from the auth-store AND opts the request out of the
   * 401-refresh retry (used during login, before the store is populated).
   */
  token?: string;
}

/** `POST /auth/login` / `POST /auth/refresh` success body (§7.4.1, camelCase). */
export interface TokenPair {
  accessToken: string;
  refreshToken: string;
  tokenType: string;
}

// ---------------------------------------------------------------------------
// Silent refresh (single-flight)
// ---------------------------------------------------------------------------

/** In-flight refresh shared by every request that 401s while it runs. */
let refreshInFlight: Promise<string> | null = null;

/**
 * Exchange the stored refresh token for a fresh pair, updating the auth-store.
 * Single-flighted: concurrent 401s await one refresh, not a stampede. On any
 * failure the session is cleared (logout) and the error re-thrown.
 *
 * Calls `fetch` directly (not `apiFetch`) so the refresh request itself can
 * never recurse into the 401-retry path.
 */
async function refreshAccessToken(): Promise<string> {
  if (refreshInFlight) return refreshInFlight;

  const { refreshToken, user } = useAuthStore.getState();
  if (!refreshToken || !user) {
    useAuthStore.getState().clearSession();
    throw new ApiClientError(401, "AUTH_NO_REFRESH", "Your session has expired.", null);
  }

  refreshInFlight = (async () => {
    const res = await fetch(`${API_BASE_URL}/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refreshToken }),
    });
    if (!res.ok) {
      useAuthStore.getState().clearSession();
      throw new ApiClientError(
        res.status,
        "AUTH_REFRESH_FAILED",
        "Your session has expired. Please sign in again.",
        null,
      );
    }
    const tokens = (await res.json()) as TokenPair;
    // Keep the existing user; only the tokens rotate.
    useAuthStore.getState().setSession({
      user,
      accessToken: tokens.accessToken,
      refreshToken: tokens.refreshToken,
    });
    return tokens.accessToken;
  })();

  try {
    return await refreshInFlight;
  } finally {
    refreshInFlight = null;
  }
}

/**
 * Core request helper. Injects `Authorization: Bearer <accessToken>`, sends/
 * receives JSON, transparently refreshes once on 401, and throws
 * `ApiClientError` on a non-2xx status with the backend envelope attached.
 */
export async function apiFetch<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { json, headers, token, ...rest } = options;

  const send = (bearer: string | null): Promise<Response> => {
    const requestHeaders = new Headers(headers);
    if (json !== undefined) {
      requestHeaders.set("Content-Type", "application/json");
    }
    if (bearer) {
      requestHeaders.set("Authorization", `Bearer ${bearer}`);
    }
    return fetch(`${API_BASE_URL}${path}`, {
      ...rest,
      headers: requestHeaders,
      body: json !== undefined ? JSON.stringify(json) : undefined,
    });
  };

  const initialToken = token ?? useAuthStore.getState().accessToken;
  let response = await send(initialToken);

  // Refresh + replay once: only for store-token requests to non-auth paths that
  // actually have a refresh token to spend. Explicit-token and /auth/* calls
  // (login/refresh) surface their 401 verbatim.
  const canRefresh =
    token === undefined && !path.startsWith("/auth/") && !!useAuthStore.getState().refreshToken;
  if (response.status === 401 && canRefresh) {
    try {
      const fresh = await refreshAccessToken();
      response = await send(fresh);
    } catch {
      // Session already cleared in refreshAccessToken; fall through to throw.
    }
  }

  if (!response.ok) {
    let body: ApiErrorBody | null = null;
    try {
      body = (await response.json()) as ApiErrorBody;
    } catch {
      body = null;
    }
    const code = body?.error?.code ?? "UNKNOWN";
    const message = body?.error?.message ?? `Request failed with status ${response.status}`;
    throw new ApiClientError(response.status, code, message, body);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

// ---------------------------------------------------------------------------
// Cursor pagination (§7.1.1 list envelope)
// ---------------------------------------------------------------------------

/** The `{items, nextCursor, hasMore}` envelope every list endpoint returns. */
export interface CursorPage<T> {
  items: T[];
  nextCursor: string | null;
  hasMore: boolean;
}

/** A query-param value the helper knows how to serialize. */
export type QueryValue = string | number | boolean | null | undefined | string[];

/**
 * Build a `?a=1&b=2` query string, skipping null/undefined and appending arrays
 * as repeated keys (matching FastAPI's `list[str]` query semantics). Returns ""
 * when no params survive.
 */
export function buildQuery(params: Record<string, QueryValue>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined) continue;
    if (Array.isArray(value)) {
      for (const item of value) search.append(key, item);
    } else {
      search.append(key, String(value));
    }
  }
  const qs = search.toString();
  return qs ? `?${qs}` : "";
}

/**
 * Fetch one cursor page from a list endpoint. `params` are the (stable) filters;
 * `cursor` is the page token (omit/`null` for the first page). Pair with
 * TanStack Query `useInfiniteQuery` using {@link getNextPageParam}.
 */
export function fetchPage<T>(
  path: string,
  params: Record<string, QueryValue> = {},
  cursor?: string | null,
): Promise<CursorPage<T>> {
  return apiFetch<CursorPage<T>>(`${path}${buildQuery({ ...params, cursor: cursor ?? undefined })}`);
}

/** `getNextPageParam` for `useInfiniteQuery`: the next cursor, or undefined at the end. */
export function getNextPageParam<T>(lastPage: CursorPage<T>): string | undefined {
  return lastPage.nextCursor ?? undefined;
}

// ---------------------------------------------------------------------------
// Auth endpoints
// ---------------------------------------------------------------------------

/** `GET /users/me` body (§7.4.1, camelCase). */
export interface CurrentUser {
  id: string;
  email: string;
  fullName: string;
  role: string;
  createdAt: string;
}

/** Posts credentials to the backend `POST /auth/login`. */
export function login(email: string, password: string): Promise<TokenPair> {
  return apiFetch<TokenPair>("/auth/login", {
    method: "POST",
    json: { email, password },
  });
}

/**
 * Fetches the current user. Pass an explicit `token` to avoid reading from the
 * auth-store — useful right after login before `setSession` has been called.
 */
export function getCurrentUser(token?: string): Promise<CurrentUser> {
  return apiFetch<CurrentUser>("/users/me", { method: "GET", token });
}
