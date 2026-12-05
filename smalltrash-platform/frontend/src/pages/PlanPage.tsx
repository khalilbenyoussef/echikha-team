import { AlertTriangle, BatteryCharging, CalendarClock, Clock, Grid3x3, Loader2, MapPinned, Route, Send, Sparkles, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import DrawControl from "../components/DrawControl";
import FeasibilityPanel from "../components/FeasibilityPanel";
import { BaseMap, FitBounds, PlannedPath, lineLatLngs } from "../components/map";
import { Stat } from "../components/ui";
import { api } from "../lib/api";
import { LOCALE, fmtArea, fmtDistance, fmtDuration } from "../lib/format";
import { useStore } from "../lib/store";
import type { GeoPolygon, Plan, Repeat } from "../lib/types";

const HFOV_DEG = 68.9; // camera of the drone (1/2.3" sensor, 4.5 mm lens), same as the backend default

// Beach next to the Mahdia medina (OSM way 43917842), ~300 m x 60 m of sand
const DEMO_ZONE: GeoPolygon = {
  type: "Polygon",
  coordinates: [[[11.0589, 35.5082], [11.0617, 35.5068], [11.062046, 35.50726], [11.059246, 35.50866], [11.0589, 35.5082]]],
};

function Slider({ label, value, min, max, step, unit, onChange, hint }: {
  label: string; value: number; min: number; max: number; step: number; unit: string; onChange: (v: number) => void; hint?: string;
}) {
  return (
    <label className="block">
      <div className="flex items-baseline justify-between text-sm">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="font-semibold tabular-nums text-emerald-700">{value}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="mt-1 w-full" />
      {hint && <div className="text-xs text-slate-500">{hint}</div>}
    </label>
  );
}

/** "YYYY-MM-DDTHH:mm" in local time, for <input type="datetime-local"> */
function localInput(d: Date) {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`;
}

export default function PlanPage() {
  const navigate = useNavigate();
  const drones = useStore((s) => s.drones);
  const [polygon, setPolygon] = useState<GeoPolygon | null>(null);
  const [alt, setAlt] = useState(20);
  const [speed, setSpeed] = useState(8);
  const [overlapPct, setOverlapPct] = useState(30);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [busy, setBusy] = useState<"plan" | "send" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState(() => `Beach scan ${new Date().toLocaleDateString(LOCALE)}`);
  const [droneId, setDroneId] = useState("");
  const [battery, setBattery] = useState<"current" | "full">("current");
  const [mode, setMode] = useState<"now" | "schedule">("now");
  const [when, setWhen] = useState(() => localInput(new Date(Date.now() + 60 * 60 * 1000)));
  const [repeat, setRepeat] = useState<Repeat>("none");
  const [until, setUntil] = useState(() => localInput(new Date(Date.now() + 7 * 86400 * 1000)).slice(0, 10));
  // default: the first drone of the user's fleet (online ones first)
  useEffect(() => {
    if (droneId && drones[droneId]) return;
    const list = Object.values(drones).sort((a, b) => Number(b.online) - Number(a.online) || a.id.localeCompare(b.id));
    if (list.length) setDroneId(list[0].id);
  }, [drones, droneId]);

  useEffect(() => {
    api.drones().then(useStore.getState().setDrones).catch(() => undefined);
  }, []);
  useEffect(() => {
    setPlan(null);
    setError(null);
  }, [polygon, alt, speed, overlapPct, droneId]);

  const footprint = 2 * alt * Math.tan(((HFOV_DEG / 2) * Math.PI) / 180);
  const spacing = footprint * (1 - overlapPct / 100);
  const params = useMemo(() => polygon && { polygon, altitude_m: alt, speed_ms: speed, overlap: overlapPct / 100, drone_id: droneId || undefined },
    [polygon, alt, speed, overlapPct, droneId]);

  async function doPlan() {
    if (!params) return;
    setBusy("plan");
    setError(null);
    try {
      setPlan(await api.plan(params));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function send() {
    if (!params) return;
    setBusy("send");
    setError(null);
    try {
      const m = await api.createMission({ ...params, name });
      if (mode === "schedule") {
        try {
          await api.scheduleMission(m.id, {
            drone_id: droneId, scheduled_at: new Date(when).toISOString(), repeat,
            repeat_until: repeat === "none" ? null : new Date(`${until}T23:59:59`).toISOString(),
          });
        } catch (e) {
          await api.deleteMission(m.id).catch(() => undefined); // refused (overlap...): do not keep a stray draft
          throw e;
        }
        navigate("/agenda");
        return;
      }
      await api.sendMission(m.id, droneId);
      navigate(`/live/${m.id}`);
    } catch (e) {
      setError((e as Error).message);
      setBusy(null);
    }
  }

  const battColor = !plan ? "" : plan.est_battery_pct > 80 ? "bg-rose-500" : plan.est_battery_pct > 60 ? "bg-amber-500" : "bg-emerald-500";

  return (
    <div className="flex h-full">
      <section className="flex w-[380px] shrink-0 flex-col overflow-y-auto border-r border-slate-200 bg-white">
        <header className="border-b border-slate-200 px-5 py-4">
          <h1 className="text-lg font-semibold">Plan a scanning mission</h1>
          <p className="text-sm text-slate-500">Draw the zone, tune the flight, check the estimate and send it to the drone.</p>
        </header>

        <div className="space-y-5 p-5">
          <div>
            <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-600 text-[11px] text-white">1</span> Zone
            </div>
            {polygon ? (
              <div className="flex items-center justify-between rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-800 ring-1 ring-emerald-200">
                <span className="flex items-center gap-2"><MapPinned className="h-4 w-4" /> Zone drawn ({polygon.coordinates[0].length - 1} vertices)</span>
                <button onClick={() => setPolygon(null)} className="text-emerald-700 hover:text-rose-600" title="Clear"><Trash2 className="h-4 w-4" /></button>
              </div>
            ) : (
              <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600 ring-1 ring-slate-200">
                Use the polygon or rectangle tool (top-left of the map) to outline the area to scan.
              </p>
            )}
            <button onClick={() => setPolygon(DEMO_ZONE)} className="mt-2 flex items-center gap-1.5 text-sm font-medium text-emerald-700 hover:underline">
              <Sparkles className="h-4 w-4" /> Load demo zone: Mahdia beach
            </button>
          </div>

          <div className="space-y-4">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-600 text-[11px] text-white">2</span> Flight parameters
            </div>
            <label className="block text-sm">
              <span className="font-medium text-slate-700">Drone</span>
              <select value={droneId} onChange={(e) => setDroneId(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm outline-none focus:border-emerald-500">
                {Object.values(drones).length === 0 && <option value="">No drone: add one in “My drones”</option>}
                {Object.values(drones).map((d) => (
                  <option key={d.id} value={d.id}>{d.name || d.id} · {d.online ? "online" : "offline"}</option>
                ))}
              </select>
            </label>
            <Slider label="Altitude" value={alt} min={10} max={60} step={1} unit=" m" onChange={setAlt}
              hint={`Camera footprint ${footprint.toFixed(1)} m wide · ${(alt * 6.17 / (4.5 * 3840) * 100).toFixed(2)} cm/px`} />
            <Slider label="Speed" value={speed} min={2} max={15} step={0.5} unit=" m/s" onChange={setSpeed} />
            <Slider label="Camera side overlap" value={overlapPct} min={0} max={80} step={5} unit=" %" onChange={setOverlapPct}
              hint={`Line spacing ${spacing.toFixed(1)} m`} />
          </div>

          <button onClick={doPlan} disabled={!polygon || busy !== null}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 py-2.5 text-sm font-semibold text-white shadow hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40">
            {busy === "plan" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Route className="h-4 w-4" />} Plan mission
          </button>

          <FeasibilityPanel params={params} droneId={droneId} battery={battery} onBattery={setBattery} />

          {error && <div className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700 ring-1 ring-rose-200">{error}</div>}

          {plan && (
            <div className="space-y-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-600 text-[11px] text-white">3</span> Estimate
              </div>
              <div className="grid grid-cols-2 gap-2">
                <Stat label="Distance" icon={<Route className="h-3 w-3" />} value={fmtDistance(plan.distance_m)} sub={`${plan.n_lines} lines · ${plan.waypoints.length} waypoints`} />
                <Stat label="Flight time" icon={<Clock className="h-3 w-3" />} value={fmtDuration(plan.est_time_s)} sub={`at ${speed} m/s`} />
                <Stat label="Area" icon={<Grid3x3 className="h-3 w-3" />} value={fmtArea(plan.area_m2)} sub={`spacing ${plan.line_spacing_m} m`} />
                <Stat label="Battery" icon={<BatteryCharging className="h-3 w-3" />} value={`${plan.est_battery_pct.toFixed(0)}%`}
                  sub={<span className="mt-1 block h-1.5 overflow-hidden rounded-full bg-slate-200"><span className={`block h-full ${battColor}`} style={{ width: `${Math.min(100, plan.est_battery_pct)}%` }} /></span>} />
              </div>
              {plan.warnings.map((w) => (
                <div key={w} className="flex gap-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-800 ring-1 ring-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> {w}
                </div>
              ))}

              <div className="space-y-3 rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                <label className="block text-sm">
                  <span className="font-medium text-slate-700">Mission name</span>
                  <input value={name} onChange={(e) => setName(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm outline-none focus:border-emerald-500" />
                </label>
                <div className="flex rounded-lg bg-white p-0.5 text-sm ring-1 ring-slate-200">
                  {(["now", "schedule"] as const).map((v) => (
                    <button key={v} onClick={() => setMode(v)} className={`flex flex-1 items-center justify-center gap-1.5 rounded-md py-1.5 ${mode === v ? "bg-slate-900 font-medium text-white" : "text-slate-600"}`}>
                      {v === "now" ? <Send className="h-3.5 w-3.5" /> : <CalendarClock className="h-3.5 w-3.5" />} {v === "now" ? "Send now" : "Schedule"}
                    </button>
                  ))}
                </div>
                {mode === "schedule" && (
                  <div className="grid grid-cols-2 gap-2 text-sm">
                    <label className="col-span-2 block">
                      <span className="font-medium text-slate-700">Take-off</span>
                      <input type="datetime-local" value={when} onChange={(e) => setWhen(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm" />
                    </label>
                    <label className="block">
                      <span className="font-medium text-slate-700">Repeat</span>
                      <select value={repeat} onChange={(e) => setRepeat(e.target.value as Repeat)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm">
                        <option value="none">Once</option><option value="daily">Daily</option><option value="weekly">Weekly</option>
                      </select>
                    </label>
                    <label className="block">
                      <span className="font-medium text-slate-700">Until</span>
                      <input type="date" value={until} disabled={repeat === "none"} onChange={(e) => setUntil(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm disabled:bg-slate-100" />
                    </label>
                  </div>
                )}
                <button onClick={send} disabled={busy !== null || !droneId}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 py-2.5 text-sm font-semibold text-white shadow hover:bg-emerald-700 disabled:opacity-50">
                  {busy === "send" ? <Loader2 className="h-4 w-4 animate-spin" /> : mode === "now" ? <Send className="h-4 w-4" /> : <CalendarClock className="h-4 w-4" />}
                  {mode === "now" ? "Send to drone" : "Schedule mission"}
                </button>
                <p className="text-xs text-slate-500">{mode === "now"
                  ? "Published as a retained MQTT message (QoS 1): the drone receives it as soon as it is online and stores it on board."
                  : "At that time the platform checks the drone is online, free and has enough battery, sends the mission and starts it after the drone's ack. Otherwise it is marked missed and you are notified."}</p>
              </div>
            </div>
          )}
        </div>
      </section>

      <div className="relative flex-1">
        <BaseMap>
          <DrawControl value={polygon} onChange={setPolygon} />
          {plan && <PlannedPath path={plan.path} />}
          {plan && <FitBounds bounds={lineLatLngs(plan.path)} fitKey={JSON.stringify(plan.path.coordinates[0])} />}
        </BaseMap>
        {!polygon && (
          <div className="pointer-events-none absolute left-1/2 top-4 z-[1000] -translate-x-1/2 rounded-full bg-slate-900/85 px-4 py-2 text-sm text-white shadow-lg">
            Draw the zone to scan with the tools on the left of the map
          </div>
        )}
      </div>
    </div>
  );
}
