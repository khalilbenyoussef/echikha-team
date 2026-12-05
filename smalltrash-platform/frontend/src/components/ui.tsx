import type { ReactNode } from "react";
import { CLASSES, classColor, classLabel } from "../lib/classes";
import { STATUS_STYLE } from "../lib/format";

export function Stat({ label, value, sub, icon }: { label: string; value: ReactNode; sub?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="rounded-xl bg-slate-50 px-3 py-2.5 ring-1 ring-slate-200">
      <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wide text-slate-500">
        {icon}
        {label}
      </div>
      <div className="mt-0.5 text-lg font-semibold tabular-nums text-slate-900">{value}</div>
      {sub && <div className="text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export function StatusPill({ status }: { status: string }) {
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold capitalize ring-1 ${STATUS_STYLE[status] ?? STATUS_STYLE.planned}`}>
      {status}
    </span>
  );
}

export function ClassChip({ cls }: { cls: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-2 py-0.5 text-xs font-medium ring-1 ring-slate-200">
      <span className="h-2.5 w-2.5 rounded-full" style={{ background: classColor(cls) }} />
      {classLabel(cls)}
    </span>
  );
}

export function ClassBars({ counts, compact = false }: { counts: Record<string, number>; compact?: boolean }) {
  const max = Math.max(1, ...Object.values(counts));
  const rows = CLASSES.filter((c) => !compact || counts[c]);
  if (compact && rows.length === 0) return <div className="text-xs text-slate-400">No detections</div>;
  return (
    <div className="space-y-1.5">
      {rows.map((c) => (
        <div key={c} className="flex items-center gap-2 text-xs">
          <span className="w-20 shrink-0 text-slate-600">{classLabel(c)}</span>
          <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-100">
            <div className="h-full rounded-full transition-all" style={{ width: `${((counts[c] ?? 0) / max) * 100}%`, background: classColor(c) }} />
          </div>
          <span className="w-8 text-right font-semibold tabular-nums text-slate-700">{counts[c] ?? 0}</span>
        </div>
      ))}
    </div>
  );
}

export function Legend() {
  return (
    <div className="flex flex-wrap gap-x-3 gap-y-1 rounded-xl bg-white/90 px-3 py-2 text-[11px] shadow backdrop-blur">
      {CLASSES.map((c) => (
        <span key={c} className="flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full ring-1 ring-white" style={{ background: classColor(c) }} />
          {classLabel(c)}
        </span>
      ))}
      <span className="flex items-center gap-1">
        <span className="h-2.5 w-2.5 rounded-full border-2 border-dashed border-amber-500" />
        late (offline)
      </span>
    </div>
  );
}
