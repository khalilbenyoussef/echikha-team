import { CalendarClock, CalendarX2, Clock, Plane, Radar, Repeat2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { StatusPill } from "../components/ui";
import { api } from "../lib/api";
import { LOCALE, fmtArea, fmtDuration } from "../lib/format";
import { useStore } from "../lib/store";
import type { Mission } from "../lib/types";

const dayKey = (iso: string) => new Date(iso).toLocaleDateString("sv-SE"); // YYYY-MM-DD in local time
const dayLabel = (iso: string) => new Date(iso).toLocaleDateString(LOCALE, { weekday: "long", day: "numeric", month: "long", year: "numeric" });
const hour = (iso: string) => new Date(iso).toLocaleTimeString(LOCALE, { hour: "2-digit", minute: "2-digit" });

/** Scheduled missions grouped by day, filtered per drone; past occurrences show what happened (sent / missed). */
export default function AgendaPage() {
  const drones = useStore((s) => s.drones);
  const statusTick = useStore((s) => s.missionStatus);
  const [missions, setMissions] = useState<Mission[]>([]);
  const [drone, setDrone] = useState("");
  const [view, setView] = useState<"upcoming" | "past">("upcoming");
  const [error, setError] = useState<string | null>(null);

  const load = () => api.missions().then(setMissions).catch((e) => setError((e as Error).message));
  useEffect(() => {
    load();
  }, [statusTick]);

  const groups = useMemo(() => {
    const list = missions
      .filter((m) => m.scheduled_at && (!drone || m.drone_id === drone))
      .filter((m) => (view === "upcoming" ? m.status === "scheduled" : m.status !== "scheduled"))
      .sort((a, b) => (view === "upcoming" ? 1 : -1) * a.scheduled_at!.localeCompare(b.scheduled_at!));
    const out: [string, Mission[]][] = [];
    for (const m of list) {
      const k = dayKey(m.scheduled_at!);
      if (out.length && out[out.length - 1][0] === k) out[out.length - 1][1].push(m);
      else out.push([k, [m]]);
    }
    return out;
  }, [missions, drone, view]);

  async function cancel(m: Mission) {
    try {
      await api.cancelMission(m.id);
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const droneIds = Array.from(new Set([...Object.keys(drones), ...missions.map((m) => m.drone_id).filter(Boolean) as string[]])).sort();

  return (
    <div className="h-full overflow-y-auto bg-slate-50">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-6 py-4">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold"><CalendarClock className="h-5 w-5 text-emerald-600" /> Agenda</h1>
          <p className="text-sm text-slate-500">Scheduled missions fly by themselves if the drone is online, free and has enough battery; otherwise they are marked missed and you are notified.</p>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex rounded-lg bg-slate-100 p-0.5 text-sm">
            {(["upcoming", "past"] as const).map((v) => (
              <button key={v} onClick={() => setView(v)} className={`rounded-md px-3 py-1 capitalize ${view === v ? "bg-white font-medium shadow" : "text-slate-600"}`}>{v}</button>
            ))}
          </div>
          <select value={drone} onChange={(e) => setDrone(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm">
            <option value="">All drones</option>
            {droneIds.map((d) => <option key={d} value={d}>{drones[d]?.name || d}</option>)}
          </select>
        </div>
      </header>

      <div className="mx-auto max-w-4xl space-y-6 p-6">
        {error && <div className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700 ring-1 ring-rose-200">{error}</div>}
        {groups.length === 0 && (
          <div className="rounded-xl bg-white p-8 text-center text-sm text-slate-500 ring-1 ring-slate-200">
            {view === "upcoming" ? <>Nothing scheduled. Plan a zone and choose <b>Schedule</b> instead of “Send now”. <Link to="/" className="text-emerald-700 hover:underline">Plan a mission</Link></> : "No past scheduled mission."}
          </div>
        )}
        {groups.map(([k, list]) => (
          <section key={k}>
            <h2 className="mb-2 text-sm font-semibold capitalize text-slate-700">{dayLabel(list[0].scheduled_at!)}</h2>
            <ul className="space-y-2">
              {list.map((m) => (
                <li key={m.id} className="flex items-center gap-4 rounded-xl bg-white p-4 ring-1 ring-slate-200">
                  <div className="w-14 text-center text-lg font-semibold tabular-nums text-slate-800">{hour(m.scheduled_at!)}</div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-medium">{m.name}</span>
                      <StatusPill status={m.status} />
                    </div>
                    <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-500">
                      <span className="flex items-center gap-1"><Plane className="h-3 w-3" />{(m.drone_id && drones[m.drone_id]?.name) || m.drone_id}</span>
                      <span className="flex items-center gap-1"><Clock className="h-3 w-3" />{fmtDuration(m.est_time_s)} · {fmtArea(m.area_m2)}</span>
                      {m.repeat && m.repeat !== "none" && (
                        <span className="flex items-center gap-1"><Repeat2 className="h-3 w-3" />{m.repeat}{m.repeat_until ? ` until ${new Date(m.repeat_until).toLocaleDateString(LOCALE)}` : ""}</span>
                      )}
                    </div>
                    {m.status_reason && (
                      <div className={`mt-1 flex items-center gap-1 text-xs ${m.status === "missed" ? "text-rose-700" : "text-slate-500"}`}>
                        {m.status === "missed" && <CalendarX2 className="h-3 w-3" />}{m.status_reason}
                      </div>
                    )}
                  </div>
                  {m.status === "scheduled" ? (
                    <button onClick={() => cancel(m)} className="rounded-md border border-rose-200 px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50">
                      Cancel{m.repeat !== "none" ? " series" : ""}
                    </button>
                  ) : m.sent_at ? (
                    <Link to={`/live/${m.id}`} className="flex items-center gap-1 text-xs font-medium text-emerald-700 hover:underline"><Radar className="h-3.5 w-3.5" /> Open</Link>
                  ) : null}
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </div>
  );
}
