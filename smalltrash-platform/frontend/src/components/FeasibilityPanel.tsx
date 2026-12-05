import { BatteryCharging, BatteryFull, CheckCircle2, Lightbulb, Loader2, OctagonAlert, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type PlanParams } from "../lib/api";
import { fmtArea, fmtDuration } from "../lib/format";
import type { Feasibility } from "../lib/types";

const LOOK = {
  green: { box: "bg-emerald-50 ring-emerald-300", text: "text-emerald-800", bar: "bg-emerald-500", icon: CheckCircle2, title: "Feasible" },
  orange: { box: "bg-amber-50 ring-amber-300", text: "text-amber-800", bar: "bg-amber-500", icon: TriangleAlert, title: "Feasible, small margin" },
  red: { box: "bg-rose-50 ring-rose-300", text: "text-rose-800", bar: "bg-rose-500", icon: OctagonAlert, title: "Not feasible on one battery" },
};

/** Live battery check for the zone + drone (debounced): green / orange (< 15 % margin) / red. */
export default function FeasibilityPanel({ params, droneId, battery, onBattery, onResult }: {
  params: PlanParams | null;
  droneId: string;
  battery: "current" | "full";
  onBattery: (b: "current" | "full") => void;
  onResult?: (f: Feasibility | null) => void;
}) {
  const [f, setF] = useState<Feasibility | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!params || !droneId) {
      setF(null);
      onResult?.(null);
      return;
    }
    let live = true;
    setLoading(true);
    const t = window.setTimeout(() => {
      api.feasibility({ ...params, drone_id: droneId, battery })
        .then((r) => { if (live) { setF(r); setError(null); onResult?.(r); } })
        .catch((e) => { if (live) { setF(null); setError((e as Error).message); onResult?.(null); } })
        .finally(() => live && setLoading(false));
    }, 400);
    return () => { live = false; window.clearTimeout(t); };
  }, [params, droneId, battery]);

  if (!params || !droneId) return null;
  const look = f ? LOOK[f.level] : null;
  const Icon = look?.icon ?? Loader2;

  return (
    <div className={`space-y-2 rounded-xl p-3 ring-1 ${look ? look.box : "bg-slate-50 ring-slate-200"}`}>
      <div className="flex items-center justify-between">
        <span className={`flex items-center gap-2 text-sm font-semibold ${look?.text ?? "text-slate-600"}`}>
          <Icon className={`h-4 w-4 ${!look ? "animate-spin" : ""}`} /> {look ? look.title : "Checking the battery…"}
          {loading && look && <Loader2 className="h-3.5 w-3.5 animate-spin opacity-60" />}
        </span>
        <div className="flex rounded-lg bg-white p-0.5 text-xs ring-1 ring-slate-200">
          {(["current", "full"] as const).map((b) => (
            <button key={b} onClick={() => onBattery(b)}
              className={`flex items-center gap-1 rounded-md px-2 py-1 ${battery === b ? "bg-slate-900 text-white" : "text-slate-600"}`}>
              {b === "current" ? <BatteryCharging className="h-3 w-3" /> : <BatteryFull className="h-3 w-3" />}
              {b === "current" ? "Current" : "Fresh"}
            </button>
          ))}
        </div>
      </div>
      {error && <div className="text-sm text-rose-700">{error}</div>}
      {f && look && (
        <>
          <div className="grid grid-cols-3 gap-2 text-center">
            <div><div className="text-[11px] uppercase text-slate-500">Margin</div><div className={`text-lg font-semibold tabular-nums ${look.text}`}>{f.margin_pct.toFixed(0)}%</div></div>
            <div><div className="text-[11px] uppercase text-slate-500">Landing at</div><div className="text-lg font-semibold tabular-nums">{Math.max(0, f.landing_soc_pct).toFixed(0)}%</div></div>
            <div><div className="text-[11px] uppercase text-slate-500">Duration</div><div className="text-lg font-semibold tabular-nums">{fmtDuration(f.duration_s)}</div></div>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-200" title={`${f.needed_wh} Wh needed of ${f.available_wh} Wh available`}>
            <div className={`h-full ${look.bar}`} style={{ width: `${Math.min(100, (f.needed_wh / Math.max(f.available_wh, 0.01)) * 100)}%` }} />
          </div>
          <div className="text-xs text-slate-600">
            {f.needed_wh.toFixed(1)} Wh needed · {f.available_wh.toFixed(1)} Wh available above the reserve ({f.model.name},
            start {f.start_soc_pct.toFixed(0)}%: {f.soc_source}). Max area on this charge: <b>{fmtArea(f.max_area_m2)}</b>.
          </div>
          {f.level === "red" && (
            <div className="text-xs text-rose-800">
              This charge covers <b>{f.coverable_pct.toFixed(0)}%</b> of the zone.
              {f.sorties.length > 0 && (
                <ul className="mt-1 space-y-0.5">
                  {f.sorties.map((s) => (
                    <li key={s.index}>Sortie {s.index}: waypoints {s.from_wp}→{s.to_wp} · {s.energy_wh.toFixed(0)} Wh · {fmtDuration(s.duration_s)} · {s.start_soc_pct.toFixed(0)}% → {Math.max(0, s.landing_soc_pct).toFixed(0)}%</li>
                  ))}
                </ul>
              )}
            </div>
          )}
          {f.warnings.map((w) => <div key={w} className="text-xs text-amber-800">⚠ {w}</div>)}
          {f.suggestions.length > 0 && (
            <ul className="space-y-1 border-t border-black/5 pt-2 text-xs text-slate-700">
              {f.suggestions.map((s) => <li key={s} className="flex gap-1.5"><Lightbulb className="h-3.5 w-3.5 shrink-0 text-amber-500" />{s}</li>)}
            </ul>
          )}
        </>
      )}
    </div>
  );
}
