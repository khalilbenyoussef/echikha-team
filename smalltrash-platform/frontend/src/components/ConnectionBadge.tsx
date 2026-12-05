import { Wifi, WifiOff } from "lucide-react";
import { AIR_MODES, type LiveDrone } from "../lib/store";
import { useNow } from "./hooks";

const STALE_S = 5;

export function linkState(drone: LiveDrone | undefined, now: number) {
  const age = drone?.lastRxMs ? Math.max(0, (now - drone.lastRxMs) / 1000) : null;
  const inAir = !!drone?.mode && AIR_MODES.includes(drone.mode);
  const online = !!drone?.online && age != null && age < STALE_S;
  return { age, inAir, online };
}

const ago = (s: number | null) =>
  s == null ? "never seen" : s < 60 ? `last seen ${Math.round(s)} s ago` : `last seen ${Math.round(s / 60)} min ago`;

export default function ConnectionBadge({ drone, compact = false }: { drone?: LiveDrone; compact?: boolean }) {
  const now = useNow(1000);
  const { age, inAir, online } = linkState(drone, now);

  if (online) {
    return (
      <div className={`flex items-center gap-2 rounded-lg bg-emerald-500/15 text-emerald-600 ring-1 ring-emerald-500/30 ${compact ? "px-2 py-1 text-[11px]" : "px-3 py-2 text-sm"}`}>
        <Wifi className={compact ? "h-3.5 w-3.5" : "h-4 w-4"} />
        <span className="font-semibold">ONLINE</span>
        {!compact && <span className="ml-auto text-xs text-emerald-700/70">telemetry {age != null ? `${age.toFixed(1)} s` : ""} ago</span>}
      </div>
    );
  }
  return (
    <div
      className={`flex items-center gap-2 rounded-lg ${
        inAir ? "pulse-red bg-rose-600 text-white" : "bg-slate-500/15 text-slate-500 ring-1 ring-slate-400/40"
      } ${compact ? "px-2 py-1 text-[11px]" : "px-3 py-2 text-sm"}`}
    >
      <WifiOff className={compact ? "h-3.5 w-3.5 shrink-0" : "h-4 w-4 shrink-0"} />
      <div className="min-w-0">
        <div className="font-semibold">
          OFFLINE{inAir ? (compact ? " · flying" : " – drone continuing mission") : ""}
        </div>
        <div className={`${compact ? "text-[10px]" : "text-xs"} ${inAir ? "text-rose-100" : ""}`}>{ago(age)}</div>
      </div>
    </div>
  );
}
