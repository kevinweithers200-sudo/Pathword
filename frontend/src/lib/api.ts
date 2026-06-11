import { useAuthStore } from "@/stores/auth-store";

/**
 * Typed fetch wrapper (§8.6).
 *
 * The browser calls the backend DIRECTLY at NEXT_PUBLIC_API_BASE_URL — no BFF
 * proxy, no Next.js rewrites, no route handlers. The bearer access token is
 * pulled from the in-memory auth-store on each request.
 *
 * TODO(§8.6): the silent `POST /auth/refresh` retry on `401 AUTH_TOKEN_EXPIRED`
 * (refresh-as-HttpOnly-cookie + request replay) arrives in Phase 6. For the
 * P1.9 scaffold we surface the error to the caller instead.
 */

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000/api/v1";

/** Backend error envelope (§7 API Design): `{ error: { code, message } }`. */
export interface ApiErrorBody {
  error: {
    code: string;
    message: string;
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
}

/**
 * Core request helper. Injects `Authorization: Bearer <accessToken>` when the
 * auth-store holds one, sends/receives JSON, and throws `ApiClientError` on a
 * non-2xx status with the backend envelope attached.
 */
export async function apiFetch<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { json, headers, ...rest } = options;

  const accessToken = useAuthStore.getState().accessToken;
  const requestHeaders = new Headers(headers);
  if (json !== undefined) {
    requestHeaders.set("Content-Type", "application/json");
  }
  if (accessToken) {
    requestHeaders.set("Authorization", `Bearer ${accessToken}`);
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...rest,
    headers: requestHeaders,
    body: json !== undefined ? JSON.stringify(json) : undefined,
  });

  if (!response.ok) {
    let body: ApiErrorBody | null = null;
    try {
      body = (await response.json()) as ApiErrorBody;
    } catch {
      body = null;
    }
    const code = body?.error?.code ?? "UNKNOWN";
    const message =
      body?.error?.message ?? `Request failed with status ${response.status}`;
    throw new ApiClientError(response.status, code, message, body);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

// ---------------------------------------------------------------------------
// Auth endpoints
// ---------------------------------------------------------------------------

/** `POST /auth/login` success body (§7.4.1, camelCase). */
export interface TokenPair {
  accessToken: string;
  refreshToken: string;
  tokenType: string;
}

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

/** Fetches the current user; uses the bearer token from the auth-store. */
export function getCurrentUser(): Promise<CurrentUser> {
  return apiFetch<CurrentUser>("/users/me", { method: "GET" });
}
