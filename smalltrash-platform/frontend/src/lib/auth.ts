import { create } from "zustand";
import type { User } from "./types";

/**
 * Session: the 15-min access token lives in memory only; the refresh token is an httpOnly cookie the page never
 * sees. On load (and before the access token expires) POST /api/auth/refresh rotates the cookie and returns a
 * fresh access token. Concurrent callers share one refresh request.
 */
interface AuthState {
  user: User | null;
  token: string | null;
  ready: boolean;
}

export const useAuth = create<AuthState>()(() => ({ user: null, token: null, ready: false }));

export interface Session {
  access_token: string;
  expires_in: number;
  user: User;
}

let refreshing: Promise<string | null> | null = null;
let timer: number | undefined;
const listeners = new Set<(signedIn: boolean) => void>();

export function onSessionChange(fn: (signedIn: boolean) => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function applySession(s: Session) {
  const wasIn = !!useAuth.getState().user;
  useAuth.setState({ user: s.user, token: s.access_token, ready: true });
  window.clearTimeout(timer);
  timer = window.setTimeout(() => void refresh(), Math.max(30, s.expires_in - 60) * 1000);
  if (!wasIn) listeners.forEach((fn) => fn(true));
}

function clear() {
  const wasIn = !!useAuth.getState().user;
  window.clearTimeout(timer);
  useAuth.setState({ user: null, token: null, ready: true });
  if (wasIn) listeners.forEach((fn) => fn(false));
}

export function refresh(): Promise<string | null> {
  if (!refreshing) {
    refreshing = fetch("/api/auth/refresh", { method: "POST" })
      .then(async (r) => {
        if (!r.ok) {
          clear();
          return null;
        }
        const s = (await r.json()) as Session;
        applySession(s);
        return s.access_token;
      })
      .catch(() => {
        // backend unreachable: keep the current state, try again later
        useAuth.setState({ ready: true });
        return useAuth.getState().token;
      })
      .finally(() => {
        refreshing = null;
      });
  }
  return refreshing;
}

export async function login(email: string, password: string) {
  const r = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : "Sign-in failed");
  applySession(j as Session);
}

export async function logout() {
  await fetch("/api/auth/logout", { method: "POST" }).catch(() => undefined);
  clear();
}

export const isAdmin = (u: User | null) => u?.role === "admin";
