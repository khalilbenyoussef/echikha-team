import { Clock, Copy, Grid3x3, Radar, Route, Table2, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import ConfirmDialog from "../components/ConfirmDialog";
import { ClassBars, Stat, StatusPill } from "../components/ui";
import { api } from "../lib/api";
import { fmtArea, fmtDateTime, fmtDistance, fmtDuration } from "../lib/format";
import type { GeoPolygon, Mission } from "../lib/types";

/** Tiny SVG footprint of the zone (no map tiles needed). */
function ZoneThumb({ polygon }: { polygon: GeoPolygon }) {
  const ring = polygon.coordinates[0];
  const lat0 = ring[0][1];
  const k = Math.cos((lat0 * Math.PI) / 180);
  const pts = ring.map(([lon, lat]) => [lon * k, -lat]);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const s = 100 / Math.max(maxX - minX, maxY - minY, 1e-9);
  const d = pts.map(([x, y]) => `${((x - minX) * s + 10).toFixed(1)},${((y - minY) * s + 10).toFixed(1)}`).join(" ");
  return (
    <svg viewBox="0 0 120 120" className="h-20 w-20 shrink-0 rounded-xl bg-slate-900 p-1">
      <polygon points={d} fill="#10b98133" stroke="#34d399" strokeWidth="3" strokeLinejoin="round" />
    </svg>
  );
}

export default function HistoryPage() {
  const [missions, setMissions] = useState<Mission[] | null>(null);
  const [toDelete, setToDelete] = useState<Mission | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.missions().then(setMissions).catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, []);

  const total = (missions ?? []).reduce((a, m) => a + (m.summary?.detections ?? 0), 0);
  const flown = (missions ?? []).filter((m) => m.started_at).length;

  return (
    <div className="h-full overflow-y-auto">
      <header className="flex items-end justify-between border-b border-slate-200 bg-white px-6 py-4">
        <div>
          <h1 className="text-lg font-semibold">Mission history</h1>
          <p className="text-sm text-slate-500">{missions?.length ?? 0} missions · {flown} flown · {total} trash items detected</p>
        </div>
        <Link to="/" className="rounded-lg bg-emerald-600 px-3 py-2 text-sm font-semibold text-white hover:bg-emerald-700">+ New mission</Link>
      </header>
      {error && <div className="m-6 rounded-lg bg-rose-50 p-3 text-sm text-rose-700">{error}</div>}
      <div className="grid gap-4 p-6 xl:grid-cols-2 2xl:grid-cols-3">
        {(missions ?? []).map((m) => {
          const s = m.summary;
          return (
            <article key={m.id} className="flex flex-col rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
              <div className="flex gap-4">
                <ZoneThumb polygon={m.polygon} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-start justify-between gap-2">
                    <h2 className="truncate font-semibold">{m.name}</h2>
                    <StatusPill status={m.status} />
                  </div>
                  <div className="text-xs text-slate-500">{fmtDateTime(m.started_at ?? m.created_at)} · {m.drone_id ?? "no drone"}</div>
                  <div className="mt-1 text-xs text-slate-500">
                    {m.altitude_m} m · {m.speed_ms} m/s · {Math.round(m.overlap * 100)}% overlap · {m.n_lines} lines
                  </div>
                </div>
              </div>
              <div className="mt-3 grid grid-cols-4 gap-2">
                <Stat label="Duration" icon={<Clock className="h-3 w-3" />} value={<span className="text-sm">{fmtDuration(s?.duration_s)}</span>} sub={`plan ${fmtDuration(m.est_time_s)}`} />
                <Stat label="Flown" icon={<Route className="h-3 w-3" />} value={<span className="text-sm">{fmtDistance(s?.distance_flown_m)}</span>} sub={`plan ${fmtDistance(m.distance_m)}`} />
                <Stat label="Covered" icon={<Grid3x3 className="h-3 w-3" />} value={<span className="text-sm">{fmtArea(s?.area_covered_m2)}</span>} sub={`${s?.coverage_pct?.toFixed(0) ?? 0}% of ${fmtArea(m.area_m2)}`} />
                <Stat label="Trash" value={<span className="text-sm">{s?.detections ?? 0}</span>} sub={`${s?.late ?? 0} late · ${s?.duplicates_ignored ?? 0} dup`} />
              </div>
              <div className="mt-3 flex-1">
                <ClassBars counts={s?.by_class ?? {}} compact />
              </div>
              <div className="mt-4 flex gap-2 border-t border-slate-100 pt-3 text-sm">
                <Link to={`/live/${m.id}`} className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-100"><Radar className="h-4 w-4" /> Live view</Link>
                <Link to={`/detections?mission=${m.id}`} className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-100"><Table2 className="h-4 w-4" /> Detections</Link>
                <button onClick={() => navigator.clipboard?.writeText(m.id)} className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-slate-500 hover:bg-slate-100" title="Copy mission id"><Copy className="h-4 w-4" /></button>
                <button onClick={() => setToDelete(m)} className="ml-auto flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-rose-600 hover:bg-rose-50"><Trash2 className="h-4 w-4" /> Delete</button>
              </div>
            </article>
          );
        })}
      </div>
      {toDelete && (
        <ConfirmDialog
          title="Delete this mission?"
          message={`"${toDelete.name}" and its ${toDelete.summary?.detections ?? 0} detections and flight track will be deleted.`}
          confirmLabel="Delete" danger
          onCancel={() => setToDelete(null)}
          onConfirm={async () => {
            const m = toDelete;
            setToDelete(null);
            try {
              await api.deleteMission(m.id);
              load();
            } catch (e) {
              setError((e as Error).message);
            }
          }}
        />
      )}
    </div>
  );
}
