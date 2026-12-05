import { BatteryMedium, Clock, Plane, Plus, Satellite, Trash2, Zap } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import ConfirmDialog from "../components/ConfirmDialog";
import ConnectionBadge from "../components/ConnectionBadge";
import { useNow } from "../components/hooks";
import { btn, ErrorLine, Field, Modal } from "../components/Modal";
import { api } from "../lib/api";
import { isAdmin, useAuth } from "../lib/auth";
import { useStore, type LiveDrone } from "../lib/store";

const reload = () => api.drones().then(useStore.getState().setDrones).catch(() => undefined);

function ago(ms: number | null, now: number) {
  if (ms == null) return "never";
  const s = Math.max(0, Math.round((now - ms) / 1000));
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

function fixLabel(d: LiveDrone) {
  if (d.gps_fix == null) return d.lat != null ? "Autopilot GPS" : "–";
  const kind = d.gps_fix >= 3 ? "3D fix" : d.gps_fix === 2 ? "2D fix" : "No fix";
  return `${kind}${d.sats != null ? ` · ${d.sats} sats` : ""}${d.mock ? " · mock" : ""}`;
}

function Row({ icon, label, value }: { icon: React.ReactNode; label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between py-1.5 text-sm">
      <span className="flex items-center gap-2 text-slate-500">{icon}{label}</span>
      <span className="font-medium text-slate-800">{value}</span>
    </div>
  );
}

function AddDrone({ onClose }: { onClose: () => void }) {
  const [serial, setSerial] = useState("");
  const [code, setCode] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const d = await api.claimDrone(serial.trim(), code.trim());
      await reload();
      useStore.getState().log("ok", `${d.name || d.id} added to your fleet`, true);
      onClose();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal title="Add a drone" onClose={onClose}>
      <form onSubmit={submit} className="space-y-3">
        <p className="text-sm text-slate-600">Enter the serial number and the claim code printed on the drone's card.</p>
        <Field label="Serial number" placeholder="ST-S1-0042" required value={serial} onChange={(e) => setSerial(e.target.value)} autoFocus />
        <Field label="Claim code" placeholder="XXXX-XXXX" required value={code} onChange={(e) => setCode(e.target.value)} className="font-mono uppercase" />
        <ErrorLine error={error} />
        <div className="flex justify-end gap-2">
          <button type="button" className={btn.ghost} onClick={onClose}>Cancel</button>
          <button className={btn.primary} disabled={busy}>{busy ? "Adding…" : "Add drone"}</button>
        </div>
      </form>
    </Modal>
  );
}

export default function MyDronesPage() {
  const drones = Object.values(useStore((s) => s.drones)).sort((a, b) => a.id.localeCompare(b.id));
  const user = useAuth((s) => s.user);
  const now = useNow(1000);
  const [adding, setAdding] = useState(false);
  const [releasing, setReleasing] = useState<LiveDrone | null>(null);

  useEffect(() => {
    void reload();
  }, []);

  const release = async (d: LiveDrone) => {
    setReleasing(null);
    try {
      await api.releaseDrone(d.id);
      await reload();
      useStore.getState().log("info", `${d.name || d.id} removed from your fleet (its missions stay in your history)`, true);
    } catch (err) {
      useStore.getState().log("error", (err as Error).message, true);
    }
  };

  return (
    <div className="flex-1 overflow-auto bg-slate-50 p-8">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">{isAdmin(user) ? "Drones" : "My drones"}</h1>
          <p className="text-sm text-slate-500">
            {isAdmin(user) ? "Every drone of the platform (administrator view)." : "The drones of your fleet. Add one with its serial number and claim code."}
          </p>
        </div>
        <button className={`${btn.primary} flex items-center gap-2`} onClick={() => setAdding(true)}>
          <Plus className="h-4 w-4" /> Add drone
        </button>
      </div>

      {drones.length === 0 && (
        <div className="rounded-2xl border-2 border-dashed border-slate-300 p-12 text-center text-slate-500">
          <Plane className="mx-auto mb-3 h-10 w-10 text-slate-300" />
          No drone in your fleet yet.
        </div>
      )}

      <div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-5">
        {drones.map((d) => (
          <div key={d.id} className="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="truncate text-lg font-semibold">{d.name || d.id}</div>
                <div className="truncate font-mono text-xs text-slate-500">{d.serial_number ?? d.id}</div>
              </div>
              <ConnectionBadge drone={d} compact />
            </div>
            <div className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-sm">
              <div className="font-medium">{d.model?.name ?? "Unknown model"}</div>
              {d.model && (
                <div className="text-xs text-slate-500">
                  {d.model.chemistry} {d.model.cells}S · {d.model.capacity_mah} mAh · {d.model.nominal_v} V
                </div>
              )}
            </div>
            <div className="mt-3 divide-y divide-slate-100">
              <Row icon={<BatteryMedium className="h-4 w-4" />} label="Battery" value={d.battery != null ? `${d.battery.toFixed(0)}%` : "–"} />
              <Row icon={<Zap className="h-4 w-4" />} label="Voltage" value={d.battery_v != null ? `${d.battery_v.toFixed(2)} V` : "–"} />
              <Row icon={<Satellite className="h-4 w-4" />} label="GPS" value={fixLabel(d)} />
              <Row icon={<Clock className="h-4 w-4" />} label="Last seen" value={ago(d.lastRxMs, now)} />
            </div>
            {d.owner !== undefined && (
              <div className="mt-2 text-xs text-slate-500">Owner: {d.owner ? d.owner.email : <em>none (in stock)</em>}</div>
            )}
            {(!isAdmin(user) || d.owner?.id === user?.id) && (
              <div className="mt-4 flex justify-end">
                <button className={`${btn.danger} flex items-center gap-1`} onClick={() => setReleasing(d)}>
                  <Trash2 className="h-3.5 w-3.5" /> Remove from fleet
                </button>
              </div>
            )}
          </div>
        ))}
      </div>

      {adding && <AddDrone onClose={() => setAdding(false)} />}
      {releasing && (
        <ConfirmDialog
          title={`Remove ${releasing.name || releasing.id}?`}
          message="The drone leaves your fleet and you can no longer command it. Your missions and detections stay in your history. Adding it again needs a new claim code."
          confirmLabel="Remove"
          danger
          onConfirm={() => void release(releasing)}
          onCancel={() => setReleasing(null)}
        />
      )}
    </div>
  );
}
