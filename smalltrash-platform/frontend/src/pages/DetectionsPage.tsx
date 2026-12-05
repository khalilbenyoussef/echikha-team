import { Download, Flame, Layers, RefreshCw, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { BaseMap, DetectionCard, DetectionMarkers, FitBounds, FlyTo, HeatLayer } from "../components/map";
import { ClassChip, Legend } from "../components/ui";
import { api, detectionQuery, download, type DetectionFilters } from "../lib/api";
import { CLASSES, classColor, classLabel } from "../lib/classes";
import { fmtDateTime } from "../lib/format";
import type { Detection, Mission } from "../lib/types";

export default function DetectionsPage() {
  const [params, setParams] = useSearchParams();
  const missionId = params.get("mission") ?? "";
  const [missions, setMissions] = useState<Mission[]>([]);
  const [classes, setClasses] = useState<string[]>([]);
  const [minConf, setMinConf] = useState(0);
  const [lateOnly, setLateOnly] = useState(false);
  const [rows, setRows] = useState<Detection[]>([]);
  const [selected, setSelected] = useState<Detection | null>(null);
  const [layer, setLayer] = useState<"markers" | "heat">("markers");
  const [sort, setSort] = useState<{ key: "ts" | "confidence" | "size_m"; dir: 1 | -1 }>({ key: "ts", dir: -1 });

  const filters: DetectionFilters = useMemo(
    () => ({ mission_id: missionId || undefined, cls: classes, min_conf: minConf, late: lateOnly ? true : undefined }),
    [missionId, classes, minConf, lateOnly],
  );

  const load = useCallback(() => api.detections(filters).then(setRows).catch(() => undefined), [filters]);

  useEffect(() => {
    api.missions().then(setMissions).catch(() => undefined);
  }, []);
  useEffect(() => {
    load();
    const t = window.setInterval(load, 5000); // live refresh while a mission is flying
    return () => window.clearInterval(t);
  }, [load]);

  const sorted = useMemo(() => {
    const k = sort.key;
    return [...rows].sort((a, b) => {
      const va = k === "ts" ? Date.parse(a.ts) : (a[k] ?? 0);
      const vb = k === "ts" ? Date.parse(b.ts) : (b[k] ?? 0);
      return (va - vb || a.seq - b.seq) * sort.dir;
    });
  }, [rows, sort]);

  const toggleClass = (c: string) => setClasses((cs) => (cs.includes(c) ? cs.filter((x) => x !== c) : [...cs, c]));
  const q = detectionQuery(filters);
  const missionName = (id: string | null) => missions.find((m) => m.id === id)?.name ?? "–";
  const th = (key: typeof sort.key, label: string) => (
    <th className="cursor-pointer select-none px-3 py-2 text-left hover:text-slate-900"
      onClick={() => setSort((s) => ({ key, dir: s.key === key ? ((-s.dir) as 1 | -1) : -1 }))}>
      {label} {sort.key === key ? (sort.dir === 1 ? "▲" : "▼") : ""}
    </th>
  );

  return (
    <div className="flex h-full flex-col">
      <header className="flex flex-wrap items-center gap-3 border-b border-slate-200 bg-white px-5 py-3">
        <h1 className="mr-2 text-lg font-semibold">Detections</h1>
        <select value={missionId} onChange={(e) => setParams(e.target.value ? { mission: e.target.value } : {})}
          className="rounded-lg border border-slate-300 px-2 py-1.5 text-sm">
          <option value="">All missions</option>
          {missions.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
        <div className="flex flex-wrap gap-1">
          {CLASSES.map((c) => {
            const on = classes.includes(c);
            return (
              <button key={c} onClick={() => toggleClass(c)}
                className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 transition ${on ? "bg-slate-900 text-white ring-slate-900" : "bg-white text-slate-700 ring-slate-300 hover:ring-slate-400"}`}>
                <span className="h-2 w-2 rounded-full" style={{ background: classColor(c) }} /> {classLabel(c)}
              </button>
            );
          })}
        </div>
        <label className="flex items-center gap-2 text-sm text-slate-600">
          Min confidence
          <input type="range" min={0} max={0.95} step={0.05} value={minConf} onChange={(e) => setMinConf(Number(e.target.value))} />
          <span className="w-9 tabular-nums font-semibold text-slate-800">{Math.round(minConf * 100)}%</span>
        </label>
        <label className="flex items-center gap-1.5 text-sm text-slate-600">
          <input type="checkbox" checked={lateOnly} onChange={(e) => setLateOnly(e.target.checked)} className="accent-amber-500" /> Late only
        </label>
        <div className="ml-auto flex items-center gap-2">
          <button onClick={load} className="rounded-lg p-2 text-slate-500 hover:bg-slate-100" title="Refresh"><RefreshCw className="h-4 w-4" /></button>
          <button onClick={() => void download(`/api/detections/export.csv?${q}`, "detections.csv")} className="flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800"><Download className="h-4 w-4" /> CSV</button>
          <button onClick={() => void download(`/api/detections/export.geojson?${q}`, "detections.geojson")} className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700"><Download className="h-4 w-4" /> GeoJSON</button>
        </div>
      </header>

      <div className="relative h-[46%] shrink-0">
        <BaseMap>
          {layer === "markers" ? <DetectionMarkers detections={rows} onSelect={setSelected} /> : <HeatLayer detections={rows} />}
          {rows.length > 0 && <FitBounds bounds={rows.map((d) => [d.lat, d.lon] as [number, number])} fitKey={`${missionId}-${rows.length > 0}`} />}
          <FlyTo target={selected ? [selected.lat, selected.lon] : null} />
        </BaseMap>
        <div className="absolute left-14 top-3 z-[1000] flex overflow-hidden rounded-lg bg-white text-sm shadow ring-1 ring-slate-200">
          <button onClick={() => setLayer("markers")} className={`flex items-center gap-1.5 px-3 py-1.5 ${layer === "markers" ? "bg-slate-900 text-white" : ""}`}><Layers className="h-4 w-4" /> Markers</button>
          <button onClick={() => setLayer("heat")} className={`flex items-center gap-1.5 px-3 py-1.5 ${layer === "heat" ? "bg-slate-900 text-white" : ""}`}><Flame className="h-4 w-4" /> Heatmap</button>
        </div>
        <div className="absolute bottom-6 left-3 z-[1000]"><Legend /></div>
        {selected && (
          <div className="absolute right-3 top-3 z-[1000] w-[270px] overflow-hidden rounded-2xl bg-white shadow-2xl ring-1 ring-slate-200">
            <button onClick={() => setSelected(null)} className="absolute right-2 top-2 z-10 rounded-full bg-white/90 p-1 shadow"><X className="h-4 w-4" /></button>
            <DetectionCard d={selected} />
          </div>
        )}
      </div>

      <div className="min-h-0 flex-1 overflow-auto bg-white">
        <table className="w-full text-sm">
          <thead className="sticky top-0 z-10 bg-slate-50 text-xs uppercase tracking-wide text-slate-500 shadow-sm">
            <tr>
              <th className="px-3 py-2 text-left">Photo</th>
              {th("ts", "Time")}
              <th className="px-3 py-2 text-left">Class</th>
              {th("confidence", "Confidence")}
              {th("size_m", "Size")}
              <th className="px-3 py-2 text-left">GPS</th>
              <th className="px-3 py-2 text-left">Mission</th>
              <th className="px-3 py-2 text-left">Seq</th>
              <th className="px-3 py-2 text-left">Delivery</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {sorted.map((d) => (
              <tr key={d.id} onClick={() => setSelected(d)}
                className={`cursor-pointer hover:bg-emerald-50/60 ${selected?.id === d.id ? "bg-emerald-50" : ""}`}>
                <td className="px-3 py-1.5">
                  {d.image_url ? <img src={d.image_url} alt="" loading="lazy" className="h-9 w-9 rounded object-cover ring-1 ring-slate-200" /> : <div className="h-9 w-9 rounded bg-slate-100" />}
                </td>
                <td className="px-3 py-1.5 tabular-nums text-slate-600">{fmtDateTime(d.ts)}</td>
                <td className="px-3 py-1.5"><ClassChip cls={d.class} /></td>
                <td className="px-3 py-1.5">
                  <div className="flex items-center gap-2">
                    <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-100"><div className="h-full bg-slate-800" style={{ width: `${d.confidence * 100}%` }} /></div>
                    <span className="tabular-nums">{(d.confidence * 100).toFixed(0)}%</span>
                  </div>
                </td>
                <td className="px-3 py-1.5 tabular-nums">{d.size_m != null ? `${d.size_m.toFixed(2)} m` : "–"}</td>
                <td className="px-3 py-1.5 font-mono text-xs text-slate-600">{d.lat.toFixed(6)}, {d.lon.toFixed(6)}</td>
                <td className="max-w-[180px] truncate px-3 py-1.5 text-slate-600">{missionName(d.mission_id)}</td>
                <td className="px-3 py-1.5 tabular-nums text-slate-500">#{d.seq}</td>
                <td className="px-3 py-1.5">
                  {d.late ? <span className="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800">late (offline)</span>
                    : <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-xs text-emerald-700">live</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && <div className="p-10 text-center text-sm text-slate-400">No detection matches the filters.</div>}
        <div className="sticky bottom-0 border-t border-slate-200 bg-white/95 px-4 py-1.5 text-xs text-slate-500">{rows.length} detections</div>
      </div>
    </div>
  );
}
