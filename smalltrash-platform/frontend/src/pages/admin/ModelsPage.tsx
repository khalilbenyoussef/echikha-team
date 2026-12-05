import { Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import ConfirmDialog from "../../components/ConfirmDialog";
import { btn, ErrorLine } from "../../components/Modal";
import { api } from "../../lib/api";
import { useStore } from "../../lib/store";
import { fmtDateTime } from "../../lib/format";
import type { Calibration, DroneModel } from "../../lib/types";

/** Predicted vs measured energy of the model's finished missions; the factor = median ratio of the last 10. */
function CalibrationPanel({ modelId, onReset }: { modelId: number; onReset: (m: DroneModel) => void }) {
  const [data, setData] = useState<{ correction_factor: number; window: number; samples: Calibration[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setData(null);
    api.calibrations(modelId).then(setData).catch((e) => setError((e as Error).message));
  }, [modelId]);
  async function reset() {
    try {
      const m = await api.resetCalibration(modelId);
      onReset(m);
      setData(await api.calibrations(modelId));
    } catch (e) {
      setError((e as Error).message);
    }
  }
  return (
    <div className="rounded-lg ring-1 ring-slate-200">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2">
        <div className="text-sm font-medium text-slate-700">
          Energy calibration <span className="font-normal text-slate-500">· correction ×{(data?.correction_factor ?? 1).toFixed(2)} = median measured / predicted of the last {data?.window ?? 10} finished missions</span>
        </div>
        <button className={btn.small} onClick={() => void reset()}>Reset to ×1.00</button>
      </div>
      <ErrorLine error={error} />
      {data && data.samples.length === 0 && <p className="px-4 py-3 text-xs text-slate-500">No finished mission with battery voltages yet.</p>}
      {data && data.samples.length > 0 && (
        <table className="w-full text-xs">
          <thead className="text-slate-500"><tr>{["Finished", "Drone", "Predicted", "Measured", "Ratio", "Voltage"].map((h) => <th key={h} className="px-4 py-1.5 text-left font-medium">{h}</th>)}</tr></thead>
          <tbody>
            {data.samples.map((c) => (
              <tr key={c.id} className={`border-t border-slate-100 ${c.used ? "" : "text-slate-400"}`}>
                <td className="px-4 py-1">{fmtDateTime(c.created_at)}</td>
                <td className="px-4 py-1 font-mono">{c.drone_id}</td>
                <td className="px-4 py-1 tabular-nums">{c.predicted_wh.toFixed(1)} Wh</td>
                <td className="px-4 py-1 tabular-nums">{c.measured_wh.toFixed(1)} Wh</td>
                <td className="px-4 py-1 tabular-nums font-medium">×{c.ratio.toFixed(2)}{!c.used && " (not counted)"}</td>
                <td className="px-4 py-1 tabular-nums">{c.start_v.toFixed(2)} → {c.end_v.toFixed(2)} V</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

type Draft = Partial<DroneModel>;
const NUM: [keyof DroneModel, string, string][] = [
  ["cells", "Cells (S)", ""], ["capacity_mah", "Capacity", "mAh"], ["nominal_v", "Nominal voltage", "V"],
  ["usable_pct", "Usable capacity", "%"], ["reserve_pct", "Mandatory reserve", "%"], ["hover_power_w", "Hover power", "W"],
  ["takeoff_climb_wh", "Take-off + climb", "Wh"], ["landing_wh", "Landing", "Wh"], ["turn_s", "Time lost per turn", "s"],
  ["max_speed_ms", "Max speed", "m/s"], ["max_altitude_m", "Max altitude", "m"], ["camera_hfov_deg", "Camera HFOV", "°"],
  ["max_wind_ms", "Max wind (info)", "m/s"],
];
const BLANK: Draft = {
  name: "", chemistry: "LiPo", cells: 4, capacity_mah: 5000, usable_pct: 90, reserve_pct: 20, hover_power_w: 180,
  cruise_power: [[0, 180], [8, 165], [12, 200]], takeoff_climb_wh: 1, landing_wh: 0.5, turn_s: 4, max_speed_ms: 15,
  max_altitude_m: 120, camera_hfov_deg: 68.9, max_wind_ms: 10,
};

function PointsTable({ title, cols, rows, onChange }: { title: string; cols: [string, string]; rows: number[][]; onChange: (r: number[][]) => void }) {
  const set = (i: number, j: number, v: string) => onChange(rows.map((r, k) => (k === i ? r.map((x, l) => (l === j ? Number(v) : x)) : r)));
  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-sm font-medium text-slate-700">
        {title}
        <button type="button" className={btn.small} onClick={() => onChange([...rows, [...(rows[rows.length - 1] ?? [0, 0])]])}>+ row</button>
      </div>
      <table className="w-full text-sm">
        <thead className="text-xs text-slate-500"><tr><th className="text-left font-medium">{cols[0]}</th><th className="text-left font-medium">{cols[1]}</th><th /></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {[0, 1].map((j) => (
                <td key={j} className="pr-2 py-0.5">
                  <input type="number" step="any" value={r[j]} onChange={(e) => set(i, j, e.target.value)} className="w-full rounded border border-slate-200 px-2 py-1" />
                </td>
              ))}
              <td className="w-6"><button type="button" className="text-slate-400 hover:text-rose-600" onClick={() => onChange(rows.filter((_, k) => k !== i))} aria-label="Remove row"><Trash2 className="h-3.5 w-3.5" /></button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ModelsPage() {
  const [models, setModels] = useState<DroneModel[]>([]);
  const [sel, setSel] = useState<number | "new" | null>(null);
  const [draft, setDraft] = useState<Draft>({});
  const [error, setError] = useState<string | null>(null);
  const [confirmDel, setConfirmDel] = useState(false);
  const load = () => api.models().then((m) => { setModels(m); return m; });

  useEffect(() => {
    load().then((m) => m[0] && pick(m[0])).catch((e) => setError(e.message));
  }, []);

  const pick = (m: DroneModel | "new") => {
    setError(null);
    if (m === "new") { setSel("new"); setDraft({ ...BLANK }); }
    else { setSel(m.id); setDraft({ ...m }); }
  };

  const save = async () => {
    setError(null);
    try {
      const body: Draft = { ...draft };
      delete body.id; delete body.energy_wh; delete body.correction_factor; delete body.calibration_reset_at;
      if (!body.soc_curve?.length) delete body.soc_curve;   // default LiPo curve
      const m = sel === "new" ? await api.createModel(body) : await api.updateModel(sel as number, body);
      await load();
      pick(m);
      useStore.getState().log("ok", `Model ${m.name} saved`, true);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const del = async () => {
    setConfirmDel(false);
    try {
      await api.deleteModel(sel as number);
      const m = await load();
      if (m[0]) pick(m[0]); else setSel(null);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const energy = ((draft.capacity_mah ?? 0) / 1000) * (draft.nominal_v ?? (draft.cells ?? 0) * 3.7);
  const usableWh = energy * ((draft.usable_pct ?? 0) - (draft.reserve_pct ?? 0)) / 100;
  const hoverMin = draft.hover_power_w ? (usableWh / draft.hover_power_w) * 60 : 0;

  return (
    <div className="flex flex-1 overflow-hidden bg-slate-50">
      <div className="w-64 shrink-0 space-y-2 overflow-auto border-r border-slate-200 bg-white p-4">
        <div className="mb-2 flex items-center justify-between">
          <h1 className="text-lg font-semibold">Drone models</h1>
          <button className={btn.small} onClick={() => pick("new")}><Plus className="inline h-3.5 w-3.5" /> New</button>
        </div>
        {models.map((m) => (
          <button key={m.id} onClick={() => pick(m)} className={`w-full rounded-lg p-3 text-left text-sm ring-1 ${sel === m.id ? "bg-emerald-50 ring-emerald-400" : "ring-slate-200 hover:bg-slate-50"}`}>
            <div className="font-medium">{m.name}</div>
            <div className="text-xs text-slate-500">{m.chemistry} {m.cells}S {m.capacity_mah} mAh · {m.energy_wh} Wh · hover {m.hover_power_w} W</div>
            {m.correction_factor !== 1 && <div className="text-xs text-amber-600">calibration ×{m.correction_factor.toFixed(2)}</div>}
          </button>
        ))}
      </div>
      {sel !== null && (
        <div className="flex-1 overflow-auto p-8">
          <div className="max-w-3xl space-y-5 rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
            <div className="flex items-end gap-3">
              <label className="flex-1 text-sm"><span className="font-medium text-slate-700">Name</span>
                <input value={draft.name ?? ""} onChange={(e) => setDraft({ ...draft, name: e.target.value })} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" />
              </label>
              <label className="text-sm"><span className="font-medium text-slate-700">Chemistry</span>
                <select value={draft.chemistry} onChange={(e) => setDraft({ ...draft, chemistry: e.target.value })} className="mt-1 block rounded-lg border border-slate-300 px-3 py-2">
                  <option>LiPo</option><option>LiHV</option><option>Li-ion</option>
                </select>
              </label>
            </div>
            <div className="grid grid-cols-3 gap-3">
              {NUM.map(([k, label, unit]) => (
                <label key={k} className="text-sm"><span className="text-slate-600">{label}{unit && ` (${unit})`}</span>
                  <input type="number" step="any" value={(draft[k] as number | null | undefined) ?? ""}
                    onChange={(e) => setDraft({ ...draft, [k]: e.target.value === "" ? null : Number(e.target.value) })}
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5" />
                </label>
              ))}
            </div>
            <div className="rounded-lg bg-slate-50 px-4 py-2 text-sm text-slate-600">
              Pack energy <b>{energy.toFixed(1)} Wh</b> · usable above the reserve <b>{usableWh.toFixed(1)} Wh</b> · ≈ <b>{hoverMin.toFixed(0)} min</b> at hover power
              {sel !== "new" && <> · learned correction <b>×{(draft.correction_factor ?? 1).toFixed(2)}</b></>}
            </div>
            <div className="grid grid-cols-2 gap-6">
              <PointsTable title="Cruise power vs speed" cols={["speed (m/s)", "power (W)"]} rows={draft.cruise_power ?? []} onChange={(r) => setDraft({ ...draft, cruise_power: r })} />
              <PointsTable title="Voltage → charge (per cell)" cols={["volts / cell", "charge (%)"]} rows={draft.soc_curve ?? []} onChange={(r) => setDraft({ ...draft, soc_curve: r })} />
            </div>
            {sel === "new" && !draft.soc_curve && <p className="text-xs text-slate-500">Empty voltage table = default LiPo curve.</p>}
            {typeof sel === "number" && (
              <CalibrationPanel modelId={sel} onReset={(m) => { setDraft((d) => ({ ...d, correction_factor: m.correction_factor })); void load(); }} />
            )}
            <ErrorLine error={error} />
            <div className="flex justify-between">
              {sel !== "new" ? <button className={btn.danger} onClick={() => setConfirmDel(true)}>Delete model</button> : <span />}
              <button className={btn.primary} onClick={() => void save()}>{sel === "new" ? "Create model" : "Save changes"}</button>
            </div>
          </div>
        </div>
      )}
      {confirmDel && (
        <ConfirmDialog title="Delete this model?" message="Only possible when no drone uses it." confirmLabel="Delete" danger onConfirm={() => void del()} onCancel={() => setConfirmDel(false)} />
      )}
    </div>
  );
}
