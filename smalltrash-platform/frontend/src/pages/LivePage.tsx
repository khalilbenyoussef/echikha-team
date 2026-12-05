import {
  ArrowUpRight, BatteryMedium, Compass, Flame, Gauge, Home, Layers, Loader2, Mountain, Navigation, OctagonX, Pause, Play,
  RotateCcw, Satellite, Unplug,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import ConfirmDialog, { type ConfirmProps } from "../components/ConfirmDialog";
import ConnectionBadge, { linkState } from "../components/ConnectionBadge";
import { useNow } from "../components/hooks";
import {
  BaseMap, DetectionMarkers, DroneMarker, FitBounds, FlownTrack, HeatLayer, PlannedPath, ZonePolygon, toLatLngs,
} from "../components/map";
import { ClassBars, Legend, Stat, StatusPill } from "../components/ui";
import { api } from "../lib/api";
import { fmtDistance, fmtDuration, fmtTime } from "../lib/format";
import { useStore } from "../lib/store";
import type { Detection, Mission, TrackPoint } from "../lib/types";

const AIR_OR_DONE = new Set(["TAKEOFF", "AUTO", "HOLD", "RTL", "LAND", "LANDED"]);
/** the rig's instruction ends with "bearing 121° (SE)": point the arrow that way (lucide's Navigation points NE) */
const bearingOf = (text: string) => {
  const m = /bearing (\d+)/.exec(text);
  return m ? Number(m[1]) - 45 : -45;
};

const EMPTY: Record<string, Detection> = {};
const NO_TRACK: TrackPoint[] = [];
const KILL_SECONDS = 30;

export default function LivePage() {
  const { missionId } = useParams();
  const navigate = useNavigate();
  const [missions, setMissions] = useState<Mission[]>([]);
  const [mission, setMission] = useState<Mission | null>(null);
  const [layer, setLayer] = useState<"markers" | "heat">("markers");
  const [confirm, setConfirm] = useState<Omit<ConfirmProps, "onCancel"> | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [killUntil, setKillUntil] = useState(0);
  const dupBase = useRef(0);
  const now = useNow(500);

  const drones = useStore((s) => s.drones);
  const detMap = useStore((s) => (missionId ? s.detections[missionId] ?? EMPTY : EMPTY));
  const track = useStore((s) => (missionId ? s.tracks[missionId] ?? NO_TRACK : NO_TRACK));
  const liveStatus = useStore((s) => (missionId ? s.missionStatus[missionId] : undefined));
  const dupLive = useStore((s) => (missionId ? s.duplicates[missionId] ?? 0 : 0));
  const events = useStore((s) => s.events);

  // pick a mission when none is in the URL: the drone's current one, else the latest
  useEffect(() => {
    api.missions().then((ms) => {
      setMissions(ms);
      if (!missionId && ms.length) {
        const current = Object.values(useStore.getState().drones).find((d) => d.mission_id)?.mission_id;
        navigate(`/live/${current && ms.some((m) => m.id === current) ? current : ms[0].id}`, { replace: true });
      }
    });
    api.drones().then(useStore.getState().setDrones).catch(() => undefined);
  }, [missionId, navigate]);

  const reload = useCallback(async () => {
    if (!missionId) return;
    const [m, tr, dets] = await Promise.all([api.mission(missionId), api.track(missionId), api.detections({ mission_id: missionId })]);
    setMission(m);
    dupBase.current = useStore.getState().duplicates[missionId] ?? 0;
    useStore.getState().seedMission(missionId, dets, tr.points.map((p) => [p[0], p[1], p[2], p[5] === "track"] as TrackPoint));
  }, [missionId]);

  useEffect(() => {
    setMission(null);
    reload().catch(() => setMission(null));
  }, [reload]);

  // refresh the summary when the mission finishes
  useEffect(() => {
    if (liveStatus && ["done", "incomplete", "aborted"].includes(liveStatus)) reload().catch(() => undefined);
  }, [liveStatus, reload]);

  const detections = useMemo(() => Object.values(detMap).sort((a, b) => a.seq - b.seq), [detMap]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const d of detections) c[d.class] = (c[d.class] ?? 0) + 1;
    return c;
  }, [detections]);

  if (!missionId || !mission) {
    return (
      <div className="flex h-full items-center justify-center text-slate-500">
        {missions.length === 0 && missionId === undefined ? (
          <div className="text-center">
            <p>No mission yet.</p>
            <Link to="/" className="font-medium text-emerald-700 hover:underline">Plan your first mission →</Link>
          </div>
        ) : (
          <Loader2 className="h-6 w-6 animate-spin" />
        )}
      </div>
    );
  }

  const status = liveStatus ?? mission.status;
  const droneId = mission.drone_id ?? Object.keys(drones)[0] ?? "";
  const drone = drones[droneId];
  const onThisMission = drone?.mission_id === mission.id;
  const { online, inAir } = linkState(drone, now);
  const progress = onThisMission ? drone?.progress ?? 0 : ["done"].includes(status) ? 1 : 0;
  const dupTotal = mission.duplicates_ignored + (dupLive - dupBase.current);
  const killLeft = Math.max(0, Math.ceil((killUntil - now) / 1000));
  const lateCount = detections.filter((d) => d.late).length;
  const mode = onThisMission ? drone?.mode : null;

  const run = async (cmd: string) => {
    setPending(cmd);
    try {
      await api.command(droneId, cmd, mission.id);
    } catch (e) {
      useStore.getState().log("error", `Command ${cmd} failed: ${(e as Error).message}`, true);
    } finally {
      setPending(null);
    }
  };
  const send = async () => {
    setPending("send");
    try {
      await api.sendMission(mission.id, droneId);
      await reload();
    } catch (e) {
      useStore.getState().log("error", `Send failed: ${(e as Error).message}`, true);
    } finally {
      setPending(null);
    }
  };
  const killLink = async () => {
    try {
      await api.networkLoss(droneId, KILL_SECONDS);
      setKillUntil(Date.now() + KILL_SECONDS * 1000 + 1500);
    } catch (e) {
      useStore.getState().log("error", `Kill switch failed: ${(e as Error).message}`, true);
    }
  };

  const canStart = online && onThisMission && ["ready", "sent"].includes(status) && !inAir;
  const canPause = online && onThisMission && ["TAKEOFF", "AUTO", "RTL"].includes(mode ?? "");
  const canResume = online && onThisMission && mode === "HOLD";
  const canRtl = online && onThisMission && inAir && mode !== "RTL" && mode !== "LAND";
  const canAbort = online && onThisMission && (inAir || status === "ready");

  const Btn = ({ cmd, label, icon: Icon, enabled, onClick, tone = "slate" }: {
    cmd: string; label: string; icon: typeof Play; enabled: boolean; onClick: () => void; tone?: "slate" | "emerald" | "amber" | "violet" | "rose";
  }) => {
    const tones = {
      slate: "bg-slate-800 hover:bg-slate-700", emerald: "bg-emerald-600 hover:bg-emerald-700", amber: "bg-amber-500 hover:bg-amber-600",
      violet: "bg-violet-600 hover:bg-violet-700", rose: "bg-rose-600 hover:bg-rose-700",
    };
    return (
      <button onClick={onClick} disabled={!enabled || pending !== null}
        className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-sm font-semibold text-white shadow-sm transition disabled:cursor-not-allowed disabled:opacity-30 ${tones[tone]}`}>
        {pending === cmd ? <Loader2 className="h-4 w-4 animate-spin" /> : <Icon className="h-4 w-4" />} {label}
      </button>
    );
  };

  return (
    <div className="flex h-full">
      <div className="relative flex-1">
        <BaseMap>
          <ZonePolygon polygon={mission.polygon} />
          {mission.path && <PlannedPath path={mission.path} dim />}
          <FlownTrack points={track} />
          {layer === "markers" ? <DetectionMarkers detections={detections} /> : <HeatLayer detections={detections} />}
          {drone?.lat != null && drone.lon != null && (onThisMission || inAir) && (
            <DroneMarker lat={drone.lat} lon={drone.lon} heading={drone.heading ?? 0} offline={!online} />
          )}
          <FitBounds bounds={toLatLngs(mission.polygon)} fitKey={mission.id} />
        </BaseMap>
        <div className="absolute bottom-6 left-3 z-[1000] max-w-[520px]"><Legend /></div>
        <div className="absolute left-14 top-3 z-[1000] flex overflow-hidden rounded-lg bg-white text-sm shadow ring-1 ring-slate-200">
          <button onClick={() => setLayer("markers")} className={`flex items-center gap-1.5 px-3 py-1.5 ${layer === "markers" ? "bg-slate-900 text-white" : "text-slate-700"}`}><Layers className="h-4 w-4" /> Markers</button>
          <button onClick={() => setLayer("heat")} className={`flex items-center gap-1.5 px-3 py-1.5 ${layer === "heat" ? "bg-slate-900 text-white" : "text-slate-700"}`}><Flame className="h-4 w-4" /> Heatmap</button>
        </div>
        {track.some((p) => p[3]) && (
          <div className="absolute right-3 top-14 z-[1000] rounded-lg bg-white/90 px-3 py-1.5 text-xs shadow">
            <span className="mr-1 inline-block h-0.5 w-5 bg-cyan-400 align-middle" /> live track
            <span className="ml-3 mr-1 inline-block h-0.5 w-5 border-t-2 border-dashed border-amber-500 align-middle" /> recorded offline
          </div>
        )}
      </div>

      <aside className="flex w-[400px] shrink-0 flex-col overflow-y-auto border-l border-slate-200 bg-white">
        <div className="space-y-3 border-b border-slate-200 p-4">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <select value={mission.id} onChange={(e) => navigate(`/live/${e.target.value}`)}
                className="w-full truncate rounded-md border-0 bg-transparent p-0 text-lg font-semibold outline-none focus:ring-0">
                {missions.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
              <div className="text-xs text-slate-500">{droneId} · {mission.altitude_m} m · {mission.speed_ms} m/s · {mission.n_lines} lines</div>
            </div>
            <StatusPill status={status} />
          </div>
          <ConnectionBadge drone={drone} />
          <div>
            <div className="mb-1 flex justify-between text-xs font-medium text-slate-600">
              <span>Mission progress</span><span className="tabular-nums">{(progress * 100).toFixed(0)}%</span>
            </div>
            <div className="h-3 overflow-hidden rounded-full bg-slate-100 ring-1 ring-slate-200">
              <div className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-cyan-400 transition-all duration-500" style={{ width: `${progress * 100}%` }} />
            </div>
          </div>
        </div>

        {drone?.instruction && AIR_OR_DONE.has(drone.mode ?? "") && (
          <div className="flex items-start gap-3 border-b border-sky-200 bg-sky-50 px-4 py-3 text-sky-900">
            <Navigation className="mt-0.5 h-5 w-5 shrink-0 text-sky-600" style={{ transform: `rotate(${bearingOf(drone.instruction)}deg)` }} />
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-600">Operator</div>
              <div className="text-sm font-medium leading-snug">{drone.instruction}</div>
            </div>
          </div>
        )}
        {(drone?.gps_fix != null || drone?.battery_v != null) && (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-200 px-4 py-2 text-xs">
            {drone?.gps_fix != null && (
              <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium ring-1 ${
                drone.gps_fix >= 3 ? "bg-emerald-50 text-emerald-700 ring-emerald-200"
                  : drone.gps_fix === 2 ? "bg-amber-50 text-amber-700 ring-amber-200" : "bg-red-50 text-red-700 ring-red-200"}`}>
                <Satellite className="h-3 w-3" />
                {drone.gps_fix >= 3 ? "3D fix" : drone.gps_fix === 2 ? "2D fix" : "No fix"}
                {drone.sats != null && ` · ${drone.sats} sats`}{drone.hdop != null && ` · HDOP ${drone.hdop.toFixed(1)}`}
              </span>
            )}
            {drone?.mock && <span className="rounded-full bg-amber-100 px-2 py-0.5 font-semibold text-amber-800 ring-1 ring-amber-300">MOCK GPS</span>}
            {drone?.battery_v != null && <span className="rounded-full bg-slate-100 px-2 py-0.5 font-medium text-slate-700 ring-1 ring-slate-200">{drone.battery_v.toFixed(2)} V</span>}
          </div>
        )}

        <div className="grid grid-cols-3 gap-2 border-b border-slate-200 p-4">
          <Stat label="Battery" icon={<BatteryMedium className="h-3 w-3" />} value={drone?.battery != null ? `${drone.battery.toFixed(0)}%` : "–"}
            sub={drone?.battery_v != null ? `${drone.battery_v.toFixed(2)} V` : undefined} />
          <Stat label="Mode" icon={<Gauge className="h-3 w-3" />} value={<span className="text-base">{drone?.mode ?? "–"}</span>} />
          <Stat label="Altitude" icon={<Mountain className="h-3 w-3" />} value={drone?.alt != null ? `${drone.alt.toFixed(0)} m` : "–"} />
          <Stat label="Speed" icon={<ArrowUpRight className="h-3 w-3" />} value={drone?.speed != null ? `${drone.speed.toFixed(1)}` : "–"} sub="m/s" />
          <Stat label="Heading" icon={<Compass className="h-3 w-3" />} value={drone?.heading != null ? `${drone.heading.toFixed(0)}°` : "–"} />
          <Stat label="Detections" value={detections.length} sub={`${lateCount} late`} />
        </div>

        <div className="space-y-2 border-b border-slate-200 p-4">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">Commands</div>
          {status === "planned" && (
            <button onClick={send} disabled={pending !== null} className="w-full rounded-lg bg-emerald-600 py-2 text-sm font-semibold text-white hover:bg-emerald-700 disabled:opacity-50">
              Send mission to {droneId}
            </button>
          )}
          <div className="grid grid-cols-3 gap-2">
            <Btn cmd="start" label="Start" icon={Play} enabled={canStart} onClick={() => run("start")} tone="emerald" />
            <Btn cmd="pause" label="Pause" icon={Pause} enabled={canPause} onClick={() => run("pause")} tone="amber" />
            <Btn cmd="resume" label="Resume" icon={RotateCcw} enabled={canResume} onClick={() => run("resume")} tone="emerald" />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Btn cmd="return_home" label="Return home" icon={Home} enabled={canRtl} tone="violet"
              onClick={() => setConfirm({ title: "Return home?", message: "The drone stops the survey and flies back to its take-off point. The mission will be marked incomplete.", confirmLabel: "Return home", onConfirm: () => { setConfirm(null); run("return_home"); } })} />
            <Btn cmd="abort" label="Abort" icon={OctagonX} enabled={canAbort} tone="rose"
              onClick={() => setConfirm({ title: "Abort the mission?", message: inAir ? "The drone stops immediately and LANDS IN PLACE. Use only if continuing is unsafe." : "The mission stored on the drone is cancelled.", confirmLabel: "Abort mission", danger: true, onConfirm: () => { setConfirm(null); run("abort"); } })} />
          </div>
          <button onClick={killLink} disabled={!online || killLeft > 0}
            className="mt-1 flex w-full items-center justify-center gap-2 rounded-lg border-2 border-dashed border-amber-400 bg-amber-50 py-2 text-sm font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50">
            <Unplug className="h-4 w-4" />
            {killLeft > 0 ? `Link down: reconnecting in ~${killLeft} s` : `Simulate connection loss ${KILL_SECONDS} s`}
          </button>
          <p className="text-[11px] text-slate-500">Demo only: the simulator drops its MQTT link (the broker fires the Last Will). The flight and detections continue on board.</p>
        </div>

        <div className="space-y-3 border-b border-slate-200 p-4">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Trash found</span>
            <span className="normal-case tracking-normal text-slate-400">{dupTotal} duplicate{dupTotal === 1 ? "" : "s"} ignored</span>
          </div>
          <ClassBars counts={counts} />
          {mission.summary && ["done", "incomplete", "aborted"].includes(status) && (
            <div className="grid grid-cols-3 gap-2 pt-1">
              <Stat label="Duration" value={<span className="text-sm">{fmtDuration(mission.summary.duration_s)}</span>} />
              <Stat label="Flown" value={<span className="text-sm">{fmtDistance(mission.summary.distance_flown_m)}</span>} />
              <Stat label="Coverage" value={<span className="text-sm">{mission.summary.coverage_pct.toFixed(0)}%</span>} />
            </div>
          )}
        </div>

        <div className="flex-1 p-4">
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">Event log</div>
          <ul className="space-y-1.5 text-xs">
            {events.slice(0, 25).map((e) => (
              <li key={e.id} className="flex gap-2">
                <span className="shrink-0 tabular-nums text-slate-400">{fmtTime(e.ts / 1000)}</span>
                <span className={e.level === "error" ? "text-rose-600" : e.level === "warn" ? "text-amber-700" : e.level === "ok" ? "text-emerald-700" : "text-slate-600"}>{e.text}</span>
              </li>
            ))}
            {events.length === 0 && <li className="text-slate-400">Waiting for events…</li>}
          </ul>
        </div>
      </aside>
      {confirm && <ConfirmDialog {...confirm} onCancel={() => setConfirm(null)} />}
    </div>
  );
}
