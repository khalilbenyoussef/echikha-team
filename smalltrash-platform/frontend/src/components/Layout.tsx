import { BatteryMedium, CalendarClock, Cpu, History, KeyRound, LogOut, Map, MapPinned, Plane, Radar, Table2, Users } from "lucide-react";
import { useState, type FormEvent } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api } from "../lib/api";
import { applySession, isAdmin, logout, useAuth } from "../lib/auth";
import { useStore } from "../lib/store";
import ConnectionBadge from "./ConnectionBadge";
import { btn, ErrorLine, Field, Modal } from "./Modal";
import Notifications from "./Notifications";
import Toasts from "./Toasts";

const NAV = [
  { to: "/", label: "Plan mission", icon: Map, end: true },
  { to: "/live", label: "Live mission", icon: Radar, end: false },
  { to: "/agenda", label: "Agenda", icon: CalendarClock, end: false },
  { to: "/detections", label: "Detections", icon: Table2, end: false },
  { to: "/history", label: "Mission history", icon: History, end: false },
  { to: "/drones", label: "My drones", icon: Plane, end: false },
];
const ADMIN_NAV = [
  { to: "/admin/users", label: "Users", icon: Users, end: false },
  { to: "/admin/models", label: "Drone models", icon: Cpu, end: false },
  { to: "/admin/drones", label: "All drones", icon: Plane, end: false },
  { to: "/admin/fleet", label: "Fleet map", icon: MapPinned, end: false },
];

function Dot({ ok, label }: { ok: boolean; label: string }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-rose-500"}`} />
      <span className="text-slate-400">{label}</span>
    </div>
  );
}

function NavItems({ items }: { items: typeof NAV }) {
  return (
    <>
      {items.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
              isActive ? "bg-emerald-600 text-white shadow" : "hover:bg-slate-800 hover:text-white"
            }`
          }
        >
          <Icon className="h-4 w-4" />
          {label}
        </NavLink>
      ))}
    </>
  );
}

function PasswordDialog({ onClose }: { onClose: () => void }) {
  const [cur, setCur] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (next !== again) return setError("The new passwords do not match");
    try {
      applySession(await api.changePassword(cur, next));
      setDone(true);
    } catch (err) {
      setError((err as Error).message);
    }
  };
  return (
    <Modal title="Change password" onClose={onClose}>
      {done ? (
        <div className="space-y-4">
          <p className="text-sm text-slate-600">Password changed. Your other devices have been signed out.</p>
          <div className="flex justify-end"><button className={btn.primary} onClick={onClose}>Close</button></div>
        </div>
      ) : (
        <form onSubmit={submit} className="space-y-3">
          <Field label="Current password" type="password" autoComplete="current-password" required value={cur} onChange={(e) => setCur(e.target.value)} />
          <Field label="New password" type="password" autoComplete="new-password" required minLength={10} value={next} onChange={(e) => setNext(e.target.value)}
            hint="At least 10 characters, mixing two of: lower case, upper case, digits, symbols." />
          <Field label="New password again" type="password" autoComplete="new-password" required value={again} onChange={(e) => setAgain(e.target.value)} />
          <ErrorLine error={error} />
          <div className="flex justify-end gap-2">
            <button type="button" className={btn.ghost} onClick={onClose}>Cancel</button>
            <button className={btn.primary}>Change password</button>
          </div>
        </form>
      )}
    </Modal>
  );
}

export default function Layout() {
  const drones = useStore((s) => s.drones);
  const ws = useStore((s) => s.wsConnected);
  const broker = useStore((s) => s.brokerConnected);
  const user = useAuth((s) => s.user);
  const [pwOpen, setPwOpen] = useState(false);

  return (
    <div className="flex h-full">
      <aside className="flex w-60 shrink-0 flex-col overflow-y-auto bg-slate-950 text-slate-300">
        <div className="flex items-center gap-3 px-5 py-5">
          <img src="/favicon.svg" alt="" className="h-9 w-9" />
          <div>
            <div className="font-semibold tracking-tight text-white">SmallTrash-Net</div>
            <div className="text-[11px] uppercase tracking-wider text-emerald-400">Drone mission control</div>
          </div>
        </div>
        <nav className="mt-1 flex flex-col gap-0.5 px-3">
          <NavItems items={NAV} />
          {isAdmin(user) && (
            <>
              <div className="mt-4 px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">Administration</div>
              <NavItems items={ADMIN_NAV} />
            </>
          )}
        </nav>

        <div className="mt-auto space-y-3 border-t border-slate-800 px-4 py-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{isAdmin(user) ? "Fleet" : "My fleet"}</div>
          {Object.values(drones).length === 0 && <div className="text-xs text-slate-500">No drone yet: add one in “My drones”</div>}
          {Object.values(drones).slice(0, 4).map((d) => (
            <div key={d.id} className="rounded-lg bg-slate-900 p-2.5">
              <div className="flex items-center justify-between">
                <span className="truncate font-mono text-xs text-white" title={d.id}>{d.name || d.id}</span>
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
        <div className="border-t border-slate-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-700 text-sm font-semibold text-white">
              {(user?.name || user?.email || "?").slice(0, 1).toUpperCase()}
            </div>
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm text-white">{user?.name}</div>
              <div className="truncate text-[11px] text-slate-500">{user?.email} · {user?.role}</div>
            </div>
            <Notifications />
          </div>
          <div className="mt-2 flex gap-1">
            <button onClick={() => setPwOpen(true)} className="flex flex-1 items-center justify-center gap-1.5 rounded-md py-1.5 text-xs hover:bg-slate-800 hover:text-white">
              <KeyRound className="h-3.5 w-3.5" /> Password
            </button>
            <button onClick={() => void logout()} className="flex flex-1 items-center justify-center gap-1.5 rounded-md py-1.5 text-xs hover:bg-slate-800 hover:text-white">
              <LogOut className="h-3.5 w-3.5" /> Sign out
            </button>
          </div>
        </div>
      </aside>
      <main className="flex min-w-0 flex-1 flex-col">
        <Outlet />
      </main>
      <Toasts />
      {pwOpen && <PasswordDialog onClose={() => setPwOpen(false)} />}
    </div>
  );
}
