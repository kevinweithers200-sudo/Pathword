import { create } from "zustand";

/** Authenticated user profile (subset of `GET /users/me`, §7.4.1). */
export interface AuthUser {
  id: string;
  email: string;
  fullName: string;
  role: string;
}

interface AuthState {
  user: AuthUser | null;
  accessToken: string | null;
  setSession: (session: { user: AuthUser; accessToken: string }) => void;
  /** Update only the access token after a silent rotation (user unchanged). */
  setAccessToken: (accessToken: string) => void;
  clearSession: () => void;
}

/**
 * Auth session store (§8.5, §8.6).
 *
 * MEMORY ONLY — the access token lives only here, never in localStorage,
 * sessionStorage, or a JS-readable cookie (§8.6). The durable refresh token is an
 * `HttpOnly; Secure; SameSite=Strict` cookie owned by the backend (§13.1) and is
 * invisible to JS. A hard reload starts here unauthenticated and rehydrates the
 * session via one silent `POST /auth/refresh` on `(app)/layout.tsx` mount.
 */
export const useAuthStore = create<AuthState>((set) => ({
  user: null,
  accessToken: null,
  setSession: ({ user, accessToken }) => set({ user, accessToken }),
  setAccessToken: (accessToken) => set({ accessToken }),
  clearSession: () => set({ user: null, accessToken: null }),
}));
