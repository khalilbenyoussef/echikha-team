// The UI is English: pin the locale so a French/Arabic browser still shows "5 Dec 2026" and "9,330".
export const LOCALE = "en-GB";

export const fmtDistance = (m: number | null | undefined) =>
  m == null ? "–" : m >= 1000 ? `${(m / 1000).toFixed(2)} km` : `${Math.round(m)} m`;

export const fmtArea = (m2: number | null | undefined) =>
  m2 == null ? "–" : m2 >= 10000 ? `${(m2 / 10000).toFixed(2)} ha` : `${Math.round(m2).toLocaleString(LOCALE)} m²`;

export function fmtDuration(s: number | null | undefined) {
  if (s == null) return "–";
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return m > 0 ? `${m} min ${sec.toString().padStart(2, "0")} s` : `${sec} s`;
}

export const fmtPct = (v: number | null | undefined, digits = 0) => (v == null ? "–" : `${v.toFixed(digits)}%`);

export const fmtTime = (iso: string | number | null | undefined) => {
  if (iso == null) return "–";
  const d = typeof iso === "number" ? new Date(iso * 1000) : new Date(iso);
  return d.toLocaleTimeString(LOCALE, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
};

export const fmtDateTime = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleString(LOCALE, { dateStyle: "medium", timeStyle: "short" }) : "–";

export const fmtCoord = (lat: number, lon: number) => `${lat.toFixed(6)}, ${lon.toFixed(6)}`;

export const STATUS_STYLE: Record<string, string> = {
  planned: "bg-slate-100 text-slate-700 ring-slate-300",
  sent: "bg-sky-50 text-sky-700 ring-sky-200",
  ready: "bg-sky-100 text-sky-800 ring-sky-300",
  flying: "bg-emerald-100 text-emerald-800 ring-emerald-300",
  paused: "bg-amber-100 text-amber-800 ring-amber-300",
  returning: "bg-violet-100 text-violet-800 ring-violet-300",
  done: "bg-emerald-600 text-white ring-emerald-700",
  incomplete: "bg-orange-100 text-orange-800 ring-orange-300",
  aborted: "bg-rose-100 text-rose-800 ring-rose-300",
  rejected: "bg-rose-100 text-rose-800 ring-rose-300",
  scheduled: "bg-indigo-50 text-indigo-700 ring-indigo-200",
  missed: "bg-rose-50 text-rose-700 ring-rose-300",
  cancelled: "bg-slate-50 text-slate-500 ring-slate-200",
};
