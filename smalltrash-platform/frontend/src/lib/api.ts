import { refresh, useAuth, type Session } from "./auth";
import type { AppNotification, Calibration, Credentials, Detection, Drone, DroneModel, Feasibility, GeoPolygon, Mission, Plan, Repeat, Summary, User } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

/** fetch with the access token; on 401 refresh the session once and retry. */
async function authFetch(url: string, init: RequestInit = {}, retried = false): Promise<Response> {
  const token = useAuth.getState().token;
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(url, { ...init, headers });
  if (res.status === 401 && !retried && !url.startsWith("/api/auth/")) {
    if (await refresh()) return authFetch(url, init, true);
  }
  return res;
}

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await authFetch(url, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

export interface PlanParams {
  polygon: GeoPolygon;
  altitude_m: number;
  speed_ms: number;
  overlap: number;
  drone_id?: string;
}

export interface DetectionFilters {
  mission_id?: string;
  cls?: string[];
  min_conf?: number;
  late?: boolean;
}

export function detectionQuery(f: DetectionFilters): string {
  const p = new URLSearchParams();
  if (f.mission_id) p.set("mission_id", f.mission_id);
  if (f.cls && f.cls.length) p.set("cls", f.cls.join(","));
  if (f.min_conf) p.set("min_conf", String(f.min_conf));
  if (f.late !== undefined) p.set("late", String(f.late));
  return p.toString();
}

/** Authenticated download (CSV / GeoJSON exports): fetch as a blob, then save it. */
export async function download(url: string, filename: string) {
  const res = await authFetch(url);
  if (!res.ok) throw new ApiError(res.status, res.statusText);
  const href = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = href;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

type NewDrone = { serial_number: string; model_id: number; name?: string; owner_id?: string | null };
type Created = { drone: Drone; credentials: Credentials; claim_code: string | null };

export const api = {
  plan: (p: PlanParams) => req<Plan>("POST", "/api/missions/plan", p),
  feasibility: (p: PlanParams & { drone_id: string; battery: "current" | "full" }) =>
    req<Feasibility>("POST", "/api/missions/feasibility", p),
  createMission: (p: PlanParams & { name: string; drone_id?: string }) => req<Mission>("POST", "/api/missions", p),
  missions: () => req<Mission[]>("GET", "/api/missions"),
  mission: (id: string) => req<Mission>("GET", `/api/missions/${id}`),
  deleteMission: (id: string) => req<void>("DELETE", `/api/missions/${id}`),
  sendMission: (id: string, drone_id: string) => req<Mission>("POST", `/api/missions/${id}/send`, { drone_id }),
  scheduleMission: (id: string, body: { drone_id: string; scheduled_at: string; repeat: Repeat; repeat_until?: string | null }) =>
    req<Mission>("POST", `/api/missions/${id}/schedule`, body),
  cancelMission: (id: string) => req<Mission>("POST", `/api/missions/${id}/cancel`),
  notifications: () => req<{ unread: number; items: AppNotification[] }>("GET", "/api/notifications"),
  readNotifications: () => req<void>("POST", "/api/notifications/read"),
  track: (id: string) =>
    req<{ points: [number, number, number, number | null, string | null, string][] }>("GET", `/api/missions/${id}/track`),
  summary: (id: string) => req<Summary>("GET", `/api/missions/${id}/summary`),
  drones: () => req<Drone[]>("GET", "/api/drones"),
  command: (droneId: string, cmd: string, mission_id?: string) =>
    req<{ cmd_id: string }>("POST", `/api/drones/${droneId}/cmd`, { cmd, mission_id }),
  networkLoss: (droneId: string, seconds: number) =>
    req<{ cmd_id: string }>("POST", `/api/drones/${droneId}/simulate/network-loss`, { seconds }),
  detections: (f: DetectionFilters) => req<Detection[]>("GET", `/api/detections?${detectionQuery(f)}`),
  // account
  changePassword: (current_password: string, new_password: string) =>
    req<Session>("POST", "/api/auth/password", { current_password, new_password }),
  // my drones
  claimDrone: (serial_number: string, claim_code: string) => req<Drone>("POST", "/api/drones/claim", { serial_number, claim_code }),
  releaseDrone: (id: string) => req<void>("DELETE", `/api/drones/${id}`),
  models: () => req<DroneModel[]>("GET", "/api/models"),
  // admin
  users: () => req<User[]>("GET", "/api/admin/users"),
  createUser: (u: { email: string; name: string; role: string; password?: string }) => req<User>("POST", "/api/admin/users", u),
  updateUser: (id: string, u: Partial<Pick<User, "name" | "role" | "active">>) => req<User>("PATCH", `/api/admin/users/${id}`, u),
  resetPassword: (id: string) => req<User>("POST", `/api/admin/users/${id}/reset-password`),
  createModel: (m: Partial<DroneModel>) => req<DroneModel>("POST", "/api/admin/models", m),
  updateModel: (id: number, m: Partial<DroneModel>) => req<DroneModel>("PATCH", `/api/admin/models/${id}`, m),
  deleteModel: (id: number) => req<void>("DELETE", `/api/admin/models/${id}`),
  calibrations: (id: number) =>
    req<{ correction_factor: number; calibration_reset_at: string | null; window: number; samples: Calibration[] }>("GET", `/api/admin/models/${id}/calibrations`),
  resetCalibration: (id: number) => req<DroneModel>("POST", `/api/admin/models/${id}/calibration/reset`),
  createDrone: (d: NewDrone) => req<Created>("POST", "/api/admin/drones", d),
  updateDrone: (id: string, d: { owner_id?: string | null; model_id?: number; name?: string; enabled?: boolean }) =>
    req<Drone>("PATCH", `/api/admin/drones/${id}`, d),
  claimCode: (id: string) => req<{ claim_code: string; serial_number: string }>("POST", `/api/admin/drones/${id}/claim-code`),
  rotateCredentials: (id: string) => req<{ credentials: Credentials }>("POST", `/api/admin/drones/${id}/credentials`),
};
