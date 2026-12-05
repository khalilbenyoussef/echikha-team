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
  | "done" | "incomplete" | "aborted" | "rejected" | "scheduled" | "missed" | "cancelled";

export type Repeat = "none" | "daily" | "weekly";

export interface Calibration {
  id: number;
  mission_id: string | null;
  drone_id: string;
  predicted_wh: number;
  measured_wh: number;
  ratio: number;
  start_v: number;
  end_v: number;
  created_at: string;
  used: boolean;
}

export interface AppNotification {
  id: number;
  kind: "missed" | "started" | "info";
  title: string;
  body: string;
  mission_id: string | null;
  created_at: string;
  read: boolean;
}

export interface Mission {
  id: string;
  name: string;
  drone_id: string | null;
  owner_id?: string | null;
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
  scheduled_at?: string | null;
  repeat?: Repeat;
  repeat_until?: string | null;
  status_reason?: string | null;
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
  /** fleet */
  name?: string | null;
  serial_number?: string | null;
  model?: ModelBrief | null;
  enabled?: boolean;
  claimed_at?: string | null;
  /** admin only */
  owner?: { id: string; email: string; name: string } | null;
  managed?: boolean;
  has_claim_code?: boolean;
}

export interface User {
  id: string;
  email: string;
  name: string;
  role: "admin" | "customer";
  active: boolean;
  created_at: string | null;
  last_login_at: string | null;
  drones?: number;
  missions?: number;
  temporary_password?: string | null;
}

export interface ModelBrief {
  id: number;
  name: string;
  chemistry: string;
  cells: number;
  capacity_mah: number;
  nominal_v: number;
}

export interface DroneModel extends ModelBrief {
  soc_curve: number[][];
  usable_pct: number;
  reserve_pct: number;
  hover_power_w: number;
  cruise_power: number[][];
  takeoff_climb_wh: number;
  landing_wh: number;
  turn_s: number;
  max_speed_ms: number;
  max_altitude_m: number;
  camera_hfov_deg: number;
  max_wind_ms: number | null;
  correction_factor: number;
  calibration_reset_at: string | null;
  energy_wh: number;
}

export interface Credentials {
  drone_id: string;
  mqtt_username: string;
  mqtt_password: string;
  drone_token: string;
  env: string;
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

export interface Sortie {
  index: number;
  from_wp: number;
  to_wp: number;
  energy_wh: number;
  duration_s: number;
  survey_m: number;
  start_soc_pct: number;
  landing_soc_pct: number;
}

export interface Feasibility {
  feasible: boolean;
  level: "green" | "orange" | "red";
  margin_pct: number;
  needed_wh: number;
  available_wh: number;
  start_soc_pct: number;
  landing_soc_pct: number;
  soc_source: string;
  duration_s: number;
  distance_m: number;
  area_m2: number;
  max_area_m2: number;
  coverable_pct: number;
  breakdown: Record<string, number>;
  sorties: Sortie[];
  suggestions: string[];
  warnings: string[];
  model: { id: number; name: string };
  n_lines: number;
}
