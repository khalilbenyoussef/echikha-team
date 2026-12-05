import type { Detection, Drone, GeoPolygon, Mission, Plan, Summary } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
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

export const api = {
  plan: (p: PlanParams) => req<Plan>("POST", "/api/missions/plan", p),
  createMission: (p: PlanParams & { name: string; drone_id?: string }) => req<Mission>("POST", "/api/missions", p),
  missions: () => req<Mission[]>("GET", "/api/missions"),
  mission: (id: string) => req<Mission>("GET", `/api/missions/${id}`),
  deleteMission: (id: string) => req<void>("DELETE", `/api/missions/${id}`),
  sendMission: (id: string, drone_id: string) => req<Mission>("POST", `/api/missions/${id}/send`, { drone_id }),
  track: (id: string) =>
    req<{ points: [number, number, number, number | null, string | null, string][] }>("GET", `/api/missions/${id}/track`),
  summary: (id: string) => req<Summary>("GET", `/api/missions/${id}/summary`),
  drones: () => req<Drone[]>("GET", "/api/drones"),
  command: (droneId: string, cmd: string, mission_id?: string) =>
    req<{ cmd_id: string }>("POST", `/api/drones/${droneId}/cmd`, { cmd, mission_id }),
  networkLoss: (droneId: string, seconds: number) =>
    req<{ cmd_id: string }>("POST", `/api/drones/${droneId}/simulate/network-loss`, { seconds }),
  detections: (f: DetectionFilters) => req<Detection[]>("GET", `/api/detections?${detectionQuery(f)}`),
};
