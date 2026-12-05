import { AlertTriangle, CheckCircle2, Info, XCircle } from "lucide-react";
import { useEffect } from "react";
import { useStore } from "../lib/store";

const STYLE = {
  ok: { cls: "border-emerald-500/40", icon: CheckCircle2, color: "text-emerald-500" },
  info: { cls: "border-sky-500/40", icon: Info, color: "text-sky-500" },
  warn: { cls: "border-amber-500/50", icon: AlertTriangle, color: "text-amber-500" },
  error: { cls: "border-rose-500/50", icon: XCircle, color: "text-rose-500" },
};

export default function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const dismiss = useStore((s) => s.dismissToast);

  useEffect(() => {
    if (!toasts.length) return;
    const t = window.setTimeout(() => dismiss(toasts[0].id), 6000);
    return () => window.clearTimeout(t);
  }, [toasts, dismiss]);

  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-[2000] flex w-96 flex-col gap-2">
      {toasts.map((t) => {
        const s = STYLE[t.level];
        const Icon = s.icon;
        return (
          <div
            key={t.id}
            onClick={() => dismiss(t.id)}
            className={`pointer-events-auto flex cursor-pointer items-start gap-3 rounded-xl border bg-white/95 p-3 text-sm shadow-lg backdrop-blur ${s.cls}`}
          >
            <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${s.color}`} />
            <span className="text-slate-700">{t.text}</span>
          </div>
        );
      })}
    </div>
  );
}
