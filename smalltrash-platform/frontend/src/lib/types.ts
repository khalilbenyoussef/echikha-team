export type GeoPolygon = { type: "Polygon"; coordinates: number[][][] };
export type GeoLine = { type: "LineString"; coordinates: number[][] };
export type Waypoint = { lat: number; lon: number; alt: number };

export interface Plan {
  waypoints: Waypoint[];
  path: GeoLine;
  polygon: GeoPolygon;
  distance_m: number;
  est_time_s: number;
  est_battery_pct: number;
  line_spacing_m: number;
  footprint_m: number;
  n_lines: number;
  area_m2: number;
  sweep_angle_deg: number;
  warnings: string[];
}

export interface Summary {
  detections: number;
  by_class: Record<string, number>;
  late: number;
  avg_confidence: number | null;
  duplicates_ignored: number;
  distance_flown_m: number;
  area_covered_m2: number;
  coverage_pct: number;
  duration_s: number | null;
}

export type MissionStatus =
  | "planned" | "sent" | "ready" | "flying" | "paused" | "returning"
  | "done" | "incomplete" | "aborted" | "rejected";

export interface Mission {
  id: string;
  name: string;
  drone_id: string | null;
  status: MissionStatus;
  altitude_m: number;
  speed_ms: number;
  overlap: number;
  hfov_deg: number;
  line_spacing_m: number;
  footprint_m: number;
  n_lines: number;
  distance_m: number;
  est_time_s: number;
  est_battery_pct: number;
  area_m2: number;
  duplicates_ignored: number;
  created_at: string;
  sent_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  polygon: GeoPolygon;
  path?: GeoLine | null;
  waypoints?: Waypoint[];
  summary?: Summary;
  warnings?: string[];
}

export interface Drone {
  id: string;
  state: "online" | "offline" | "flying" | "done";
  online: boolean;
  mission_id: string | null;
  last_seen: string | null;
  last_seen_s_ago: number | null;
  lat: number | null;
  lon: number | null;
  alt: number | null;
  heading: number | null;
  speed: number | null;
  battery: number | null;
  progress: number | null;
  mode: string | null;
  /** optional telemetry (rig prototype: ESP32 GPS + battery divider) */
  battery_v?: number | null;
  gps_fix?: number | null;
  sats?: number | null;
  hdop?: number | null;
  mock?: boolean | null;
  /** operator guidance in rig mode ("survey line 2: walk to its end - 12 m ...") */
  instruction?: string | null;
}

export interface Detection {
  id: string;
  seq: number;
  drone_id: string;
  mission_id: string | null;
  ts: string;
  class: string;
  confidence: number;
  lat: number;
  lon: number;
  size_m: number | null;
  drone: { lat: number | null; lon: number | null; alt: number | null; heading: number | null };
  image_key: string | null;
  image_url: string | null;
  late: boolean;
  received_at: string | null;
}

export interface Telemetry {
  ts: number;
  lat: number;
  lon: number;
  alt: number;
  heading: number | null;
  speed: number;
  battery: number | null;
  progress: number;
  mode: string;
  mission_id: string | null;
  battery_v?: number;
  gps_fix?: number;
  sats?: number;
  hdop?: number;
  mock?: boolean;
  instruction?: string;
}

/** [unix seconds, lat, lon, recorded offline?] */
export type TrackPoint = [number, number, number, boolean];
