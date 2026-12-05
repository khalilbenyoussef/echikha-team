import { Check, Copy, X } from "lucide-react";
import { useState, type InputHTMLAttributes, type ReactNode } from "react";

export function Modal({ title, onClose, children, width = 440 }: { title: string; onClose: () => void; children: ReactNode; width?: number }) {
  return (
    <div className="fixed inset-0 z-[3000] flex items-center justify-center bg-slate-950/50 backdrop-blur-sm" onClick={onClose}>
      <div className="max-h-[90vh] overflow-auto rounded-2xl bg-white p-6 shadow-2xl" style={{ width }} onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-lg font-semibold">{title}</h3>
          <button onClick={onClose} className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700" aria-label="Close">
            <X className="h-5 w-5" />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function Field({ label, hint, ...props }: { label: string; hint?: string } & InputHTMLAttributes<HTMLInputElement>) {
  return (
    <label className="block text-sm">
      <span className="font-medium text-slate-700">{label}</span>
      <input {...props} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-emerald-500 disabled:bg-slate-50" />
      {hint && <span className="mt-1 block text-xs text-slate-500">{hint}</span>}
    </label>
  );
}

export function CopyBox({ label, value, mono = true }: { label: string; value: string; mono?: boolean }) {
  const [done, setDone] = useState(false);
  return (
    <div className="text-sm">
      <div className="mb-1 font-medium text-slate-700">{label}</div>
      <div className="flex items-start gap-2 rounded-lg bg-slate-900 p-2.5 text-emerald-300">
        <pre className={`flex-1 whitespace-pre-wrap break-all text-xs ${mono ? "font-mono" : ""}`}>{value}</pre>
        <button
          onClick={() => navigator.clipboard?.writeText(value).then(() => { setDone(true); setTimeout(() => setDone(false), 1500); })}
          className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
          aria-label={`Copy ${label}`}
        >
          {done ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
}

export const btn = {
  primary: "rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white shadow hover:bg-emerald-700 disabled:opacity-50",
  ghost: "rounded-lg px-3 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100 disabled:opacity-50",
  small: "rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50",
  danger: "rounded-md border border-rose-200 px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50",
};

export function ErrorLine({ error }: { error: string | null }) {
  return error ? <div className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</div> : null;
}
