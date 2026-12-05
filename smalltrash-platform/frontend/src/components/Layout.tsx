import { BatteryMedium, History, Map, Radar, Table2 } from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";
import { useStore } from "../lib/store";
import ConnectionBadge from "./ConnectionBadge";
import Toasts from "./Toasts";

const NAV = [
  { to: "/", label: "Plan mission", icon: Map, end: true },
  { to: "/live", label: "Live mission", icon: Radar, end: false },
  { to: "/detections", label: "Detections", icon: Table2, end: false },
  { to: "/history", label: "Mission history", icon: History, end: false },
];

function Dot({ ok, label }: { ok: boolean; label: string }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-rose-500"}`} />
      <span className="text-slate-400">{label}</span>
    </div>
  );
}

export default function Layout() {
  const drones = useStore((s) => s.drones);
  const ws = useStore((s) => s.wsConnected);
  const broker = useStore((s) => s.brokerConnected);

  return (
    <div className="flex h-full">
      <aside className="flex w-60 shrink-0 flex-col bg-slate-950 text-slate-300">
        <div className="flex items-center gap-3 px-5 py-5">
          <img src="/favicon.svg" alt="" className="h-9 w-9" />
          <div>
            <div className="font-semibold tracking-tight text-white">SmallTrash-Net</div>
            <div className="text-[11px] uppercase tracking-wider text-emerald-400">Drone mission control</div>
          </div>
        </div>
        <nav className="mt-2 flex flex-col gap-1 px-3">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                  isActive ? "bg-emerald-600 text-white shadow" : "hover:bg-slate-800 hover:text-white"
                }`
              }
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="mt-auto space-y-3 border-t border-slate-800 px-4 py-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Fleet</div>
          {Object.values(drones).length === 0 && <div className="text-xs text-slate-500">No drone registered</div>}
          {Object.values(drones).map((d) => (
            <div key={d.id} className="rounded-lg bg-slate-900 p-2.5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs text-white">{d.id}</span>
                <span className="flex items-center gap-1 text-xs text-slate-400">
                  <BatteryMedium className="h-3.5 w-3.5" />
                  {d.battery != null ? `${d.battery.toFixed(0)}%` : "–"}
                </span>
              </div>
              <div className="mt-2">
                <ConnectionBadge drone={d} compact />
              </div>
            </div>
          ))}
          <div className="space-y-1 pt-1">
            <Dot ok={ws} label={ws ? "Live updates connected" : "Live updates reconnecting…"} />
            <Dot ok={broker} label={broker ? "MQTT broker reachable" : "MQTT broker unreachable"} />
          </div>
        </div>
      </aside>
      <main className="flex min-w-0 flex-1 flex-col">
        <Outlet />
      </main>
      <Toasts />
    </div>
  );
}
