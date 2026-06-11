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
  /**
   * TODO(§8.6): the refresh token is held in memory for the MVP because the
   * P1.6 backend returns it in the login JSON body. Phase 6 moves it to an
   * `HttpOnly; Secure; SameSite=Strict` cookie with silent `POST /auth/refresh`
   * on `(app)/layout.tsx` mount; at that point this field is removed.
   */
  refreshToken: string | null;
  setSession: (session: {
    user: AuthUser;
    accessToken: string;
    refreshToken: string;
  }) => void;
  clearSession: () => void;
}

/**
 * Auth session store (§8.5, §8.6).
 *
 * MEMORY ONLY — deliberately never persisted to localStorage/sessionStorage
 * or a JS-readable cookie (§8.6). A hard reload starts unauthenticated by
 * design; Phase 6 restores the session via the silent refresh flow.
 */
export const useAuthStore = create<AuthState>((set) => ({
  user: null,
  accessToken: null,
  refreshToken: null,
  setSession: ({ user, accessToken, refreshToken }) =>
    set({ user, accessToken, refreshToken }),
  clearSession: () =>
    set({ user: null, accessToken: null, refreshToken: null }),
}));
