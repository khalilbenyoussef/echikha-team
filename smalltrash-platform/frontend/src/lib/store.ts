import { create } from "zustand";
import { refresh, useAuth } from "./auth";
import type { Detection, Drone, Telemetry, TrackPoint } from "./types";

export interface LiveDrone extends Drone {
  /** local receive time (ms) of the last telemetry: immune to clock skew between drone and browser */
  lastRxMs: number | null;
}

export interface LogEvent {
  id: number;
  ts: number;
  level: "info" | "ok" | "warn" | "error";
  text: string;
}

export interface Toast extends LogEvent {}

interface State {
  wsConnected: boolean;
  brokerConnected: boolean;
  drones: Record<string, LiveDrone>;
  /** live detections per mission (deduplicated by id) */
  detections: Record<string, Record<string, Detection>>;
  /** live flight track per mission */
  tracks: Record<string, TrackPoint[]>;
  missionStatus: Record<string, string>;
  duplicates: Record<string, number>;
  events: LogEvent[];
  toasts: Toast[];
  /** bumped on every notification addressed to me (the bell refetches) */
  notifTick: number;
  setDrones: (d: Drone[]) => void;
  seedMission: (missionId: string, dets: Detection[], track: TrackPoint[]) => void;
  log: (level: LogEvent["level"], text: string, toast?: boolean) => void;
  dismissToast: (id: number) => void;
}

let nextId = 1;

export const useStore = create<State>()((set) => ({
  wsConnected: false,
  brokerConnected: false,
  drones: {},
  detections: {},
  tracks: {},
  missionStatus: {},
  duplicates: {},
  events: [],
  toasts: [],
  notifTick: 0,
  setDrones: (list) =>
    set((s) => {
      // the list is the caller's whole fleet: drones released or reassigned disappear
      const drones: Record<string, LiveDrone> = {};
      for (const d of list) {
        const prev = s.drones[d.id];
        drones[d.id] = {
          ...d,
          lastRxMs: prev?.lastRxMs ?? (d.last_seen_s_ago != null ? Date.now() - d.last_seen_s_ago * 1000 : null),
        };
      }
      return { drones };
    }),
  seedMission: (missionId, dets, track) =>
    set((s) => {
      const merged = { ...(s.detections[missionId] ?? {}) };
      for (const d of dets) merged[d.id] = d;
      const live = s.tracks[missionId] ?? [];
      const all = [...track, ...live].sort((a, b) => a[0] - b[0]);
      return { detections: { ...s.detections, [missionId]: merged }, tracks: { ...s.tracks, [missionId]: all } };
    }),
  log: (level, text, toast = false) =>
    set((s) => {
      const e = { id: nextId++, ts: Date.now(), level, text };
      return {
        events: [e, ...s.events].slice(0, 80),
        toasts: toast ? [...s.toasts, e].slice(-4) : s.toasts,
      };
    }),
  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));

// ------------------------------------------------------------------ WebSocket
export const AIR_MODES = ["TAKEOFF", "AUTO", "HOLD", "RTL", "LAND"];

type WsMsg = { type: string; drone_id?: string; user_id?: string; data: any };

function handle(msg: WsMsg) {
  const st = useStore.getState();
  const id = msg.drone_id ?? "";
  switch (msg.type) {
    case "snapshot":
      st.setDrones(msg.data.drones);
      useStore.setState({ brokerConnected: msg.data.broker_connected });
      break;
    case "broker":
      useStore.setState({ brokerConnected: msg.data.connected });
      st.log(msg.data.connected ? "ok" : "error", msg.data.connected ? "Backend connected to the MQTT broker" : "MQTT broker unreachable", !msg.data.connected);
      break;
    case "telemetry": {
      const t = msg.data as Telemetry;
      useStore.setState((s) => {
        const prev = s.drones[id];
        const drone: LiveDrone = {
          ...(prev ?? ({ id, state: "online", online: true, mission_id: null, last_seen: null, last_seen_s_ago: 0 } as LiveDrone)),
          lat: t.lat, lon: t.lon, alt: t.alt, heading: t.heading ?? prev?.heading ?? null, speed: t.speed,
          battery: t.battery, progress: t.progress, mode: t.mode, mission_id: t.mission_id ?? prev?.mission_id ?? null,
          battery_v: t.battery_v ?? prev?.battery_v ?? null, gps_fix: t.gps_fix ?? prev?.gps_fix ?? null,
          sats: t.sats ?? prev?.sats ?? null, hdop: t.hdop ?? prev?.hdop ?? null, mock: t.mock ?? null,
          instruction: t.instruction ?? null,
          // live telemetry only flows while the link is up (offline points arrive later as a "track" batch)
          online: true,
          state: prev && prev.state !== "offline" ? prev.state : AIR_MODES.includes(t.mode) ? "flying" : "online",
          lastRxMs: Date.now(),
        };
        const tracks = { ...s.tracks };
        if (t.mission_id && t.mode !== "LANDED") {
          tracks[t.mission_id] = [...(tracks[t.mission_id] ?? []), [t.ts, t.lat, t.lon, false] as TrackPoint];
        }
        return { drones: { ...s.drones, [id]: drone }, tracks };
      });
      break;
    }
    case "track": {
      const { mission_id, points } = msg.data as { mission_id: string | null; points: [number, number, number][] };
      if (mission_id) {
        useStore.setState((s) => {
          const merged = [...(s.tracks[mission_id] ?? []), ...points.map((p) => [p[0], p[1], p[2], true] as TrackPoint)];
          merged.sort((a, b) => a[0] - b[0]);
          return { tracks: { ...s.tracks, [mission_id]: merged } };
        });
      }
      st.log("warn", `${id}: recovered ${points.length} telemetry points recorded while offline`, true);
      break;
    }
    case "detection": {
      const d = msg.data as Detection;
      const mid = d.mission_id ?? "none";
      useStore.setState((s) => ({
        detections: { ...s.detections, [mid]: { ...(s.detections[mid] ?? {}), [d.id]: d } },
      }));
      if (d.late) st.log("warn", `Late detection #${d.seq} (${d.class}) received after reconnect`);
      break;
    }
    case "duplicate": {
      const mid = msg.data.mission_id ?? "none";
      useStore.setState((s) => ({ duplicates: { ...s.duplicates, [mid]: (s.duplicates[mid] ?? 0) + 1 } }));
      st.log("info", `Duplicate detection #${msg.data.seq} ignored (idempotent insert)`);
      break;
    }
    case "status": {
      const { state, online, mission_id } = msg.data;
      useStore.setState((s) => {
        const prev = s.drones[id];
        return {
          drones: {
            ...s.drones,
            [id]: { ...(prev ?? ({ id, lastRxMs: null } as LiveDrone)), state, online, mission_id: mission_id ?? prev?.mission_id ?? null },
          },
        };
      });
      if (!online) st.log("error", `${id} went OFFLINE (Last Will): the drone continues its mission autonomously`, true);
      else st.log("ok", `${id} is ${state}`);
      break;
    }
    case "ack": {
      const { ok, msg: text, cmd } = msg.data;
      st.log(ok ? "ok" : "error", `${id} ${ok ? "acknowledged" : "refused"} ${cmd ?? "command"}${text ? `: ${text}` : ""}`, true);
      break;
    }
    case "mission":
      useStore.setState((s) => ({ missionStatus: { ...s.missionStatus, [msg.data.id]: msg.data.status } }));
      break;
    case "notification":
      if (msg.user_id !== useAuth.getState().user?.id) break; // (admins also receive other users' events)
      st.log(msg.data.kind === "missed" ? "error" : "ok", `${msg.data.title}: ${msg.data.body}`, true);
      useStore.setState((s) => ({ notifTick: s.notifTick + 1 }));
      break;
  }
}

let started = false;
let socket: WebSocket | null = null;
let retryTimer: number | undefined;

/** Close the live link and forget everything (sign-out or user switch). */
export function stopLive() {
  started = false;
  window.clearTimeout(retryTimer);
  socket?.close();
  socket = null;
  useStore.setState({ wsConnected: false, drones: {}, detections: {}, tracks: {}, missionStatus: {}, duplicates: {}, events: [], toasts: [] });
}

export function startLive() {
  if (started) return;
  started = true;
  let delay = 500;
  const connect = () => {
    if (!started) return;
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    socket = ws;
    let ping: number | undefined;
    ws.onopen = async () => {
      // first message = access token (never in the URL, so it stays out of proxy logs)
      const token = useAuth.getState().token ?? (await refresh());
      if (!token || ws.readyState !== WebSocket.OPEN) {
        ws.close();
        return;
      }
      ws.send(JSON.stringify({ type: "auth", token }));
      delay = 500;
      useStore.setState({ wsConnected: true });
      ping = window.setInterval(() => ws.readyState === WebSocket.OPEN && ws.send("ping"), 20000);
    };
    ws.onmessage = (ev) => {
      try {
        handle(JSON.parse(ev.data));
      } catch (e) {
        console.error("bad ws message", e);
      }
    };
    ws.onclose = (ev) => {
      window.clearInterval(ping);
      useStore.setState({ wsConnected: false });
      if (!started || socket !== ws) return;
      if (ev.code === 4401) void refresh(); // token expired / rights changed: get a new one before reconnecting
      retryTimer = window.setTimeout(connect, delay);
      delay = Math.min(delay * 2, 8000);
    };
  };
  connect();
}
