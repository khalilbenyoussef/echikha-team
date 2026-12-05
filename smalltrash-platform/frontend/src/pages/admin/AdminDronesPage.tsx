import { Plus } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import ConnectionBadge from "../../components/ConnectionBadge";
import { btn, CopyBox, ErrorLine, Field, Modal } from "../../components/Modal";
import { api } from "../../lib/api";
import { useStore } from "../../lib/store";
import type { Credentials, Drone, DroneModel, User } from "../../lib/types";

type Secret = { title: string; serial?: string; code?: string | null; creds?: Credentials };

export default function AdminDronesPage() {
  const [drones, setDrones] = useState<Drone[]>([]);
  const [models, setModels] = useState<DroneModel[]>([]);
  const [users, setUsers] = useState<User[]>([]);
  const [creating, setCreating] = useState(false);
  const [secret, setSecret] = useState<Secret | null>(null);
  const live = useStore((s) => s.drones);

  const load = () =>
    api.drones().then((d) => { setDrones(d); useStore.getState().setDrones(d); }).catch((e) => useStore.getState().log("error", e.message, true));
  useEffect(() => {
    void load();
    api.models().then(setModels).catch(() => undefined);
    api.users().then(setUsers).catch(() => undefined);
  }, []);

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
      await load();
    } catch (e) {
      useStore.getState().log("error", (e as Error).message, true);
    }
  };

  return (
    <div className="flex-1 overflow-auto bg-slate-50 p-8">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">All drones</h1>
          <p className="text-sm text-slate-500">New drones get their broker account immediately (no restart), with access to their own topics only.</p>
        </div>
        <button className={`${btn.primary} flex items-center gap-2`} onClick={() => setCreating(true)}><Plus className="h-4 w-4" /> New drone</button>
      </div>
      <div className="overflow-hidden rounded-2xl bg-white shadow-sm ring-1 ring-slate-200">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-500">
            <tr><th className="px-4 py-3">Drone</th><th>Link</th><th>Model</th><th>Owner</th><th>Account</th><th /></tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {drones.map((d) => (
              <tr key={d.id} className={d.enabled === false ? "opacity-50" : ""}>
                <td className="px-4 py-3">
                  <div className="font-medium">{d.name || d.id}</div>
                  <div className="font-mono text-xs text-slate-500">{d.serial_number} · {d.id}</div>
                </td>
                <td><ConnectionBadge drone={live[d.id] ?? { ...d, lastRxMs: null }} compact /></td>
                <td>
                  <select value={d.model?.id ?? ""} onChange={(e) => act(() => api.updateDrone(d.id, { model_id: Number(e.target.value) }))} className="rounded-md border border-slate-200 px-2 py-1 text-xs">
                    {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                  </select>
                </td>
                <td>
                  <select value={d.owner?.id ?? ""} onChange={(e) => act(() => api.updateDrone(d.id, { owner_id: e.target.value || null }))} className="max-w-48 rounded-md border border-slate-200 px-2 py-1 text-xs">
                    <option value="">— none (in stock) —</option>
                    {users.filter((u) => u.active).map((u) => <option key={u.id} value={u.id}>{u.email}</option>)}
                  </select>
                </td>
                <td className="text-xs text-slate-500">{d.managed ? "dynamic (admin)" : ".env (static)"}{d.has_claim_code && <div className="text-emerald-600">claim code issued</div>}</td>
                <td className="space-x-1 whitespace-nowrap pr-4 text-right">
                  {!d.owner && (
                    <button className={btn.small} onClick={() => act(async () => { const r = await api.claimCode(d.id); setSecret({ title: "New claim code", serial: r.serial_number, code: r.claim_code }); })}>Claim code</button>
                  )}
                  {d.managed && (
                    <button className={btn.small} onClick={() => act(async () => { const r = await api.rotateCredentials(d.id); setSecret({ title: "New credentials", creds: r.credentials }); })}>Rotate credentials</button>
                  )}
                  <button className={d.enabled === false ? btn.small : btn.danger} onClick={() => act(() => api.updateDrone(d.id, { enabled: d.enabled === false }))}>{d.enabled === false ? "Enable" : "Disable"}</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {creating && (
        <NewDrone models={models} users={users} onClose={() => setCreating(false)}
          onCreated={(r) => { setCreating(false); void load(); setSecret({ title: `Drone ${r.drone.id} created`, serial: r.drone.serial_number ?? "", code: r.claim_code, creds: r.credentials }); }} />
      )}
      {secret && (
        <Modal title={secret.title} onClose={() => setSecret(null)} width={520}>
          <div className="space-y-3">
            <p className="text-sm text-amber-700">Shown only once. Copy it now.</p>
            {secret.code && <CopyBox label={`Claim code for ${secret.serial} (give it to the customer)`} value={secret.code} />}
            {secret.creds && <CopyBox label="Drone configuration (jetson.env / agent environment)" value={secret.creds.env} />}
            <div className="flex justify-end"><button className={btn.primary} onClick={() => setSecret(null)}>Done</button></div>
          </div>
        </Modal>
      )}
    </div>
  );
}

function NewDrone({ models, users, onClose, onCreated }: {
  models: DroneModel[]; users: User[]; onClose: () => void;
  onCreated: (r: { drone: Drone; credentials: Credentials; claim_code: string | null }) => void;
}) {
  const [serial, setSerial] = useState("");
  const [name, setName] = useState("");
  const [model, setModel] = useState(models[0]?.id ?? 0);
  const [owner, setOwner] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      onCreated(await api.createDrone({ serial_number: serial.trim(), model_id: model, name: name || undefined, owner_id: owner || null }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal title="New drone" onClose={onClose}>
      <form onSubmit={submit} className="space-y-3">
        <Field label="Serial number" placeholder="ST-S1-0042" required value={serial} onChange={(e) => setSerial(e.target.value)} autoFocus
          hint={`Drone id / MQTT user: ${serial.trim().toLowerCase().replace(/\./g, "-") || "…"}`} />
        <Field label="Name (optional)" value={name} onChange={(e) => setName(e.target.value)} />
        <label className="block text-sm"><span className="font-medium text-slate-700">Model</span>
          <select value={model} onChange={(e) => setModel(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm">
            {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </label>
        <label className="block text-sm"><span className="font-medium text-slate-700">Owner</span>
          <select value={owner} onChange={(e) => setOwner(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm">
            <option value="">None: issue a claim code for the customer</option>
            {users.filter((u) => u.active).map((u) => <option key={u.id} value={u.id}>{u.email}</option>)}
          </select>
        </label>
        <ErrorLine error={error} />
        <div className="flex justify-end gap-2"><button type="button" className={btn.ghost} onClick={onClose}>Cancel</button><button className={btn.primary} disabled={busy}>{busy ? "Creating…" : "Create drone"}</button></div>
      </form>
    </Modal>
  );
}
