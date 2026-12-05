import { Plus } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { btn, CopyBox, ErrorLine, Field, Modal } from "../../components/Modal";
import { api } from "../../lib/api";
import { useAuth } from "../../lib/auth";
import { fmtDateTime } from "../../lib/format";
import { useStore } from "../../lib/store";
import type { User } from "../../lib/types";

export default function UsersPage() {
  const me = useAuth((s) => s.user);
  const [users, setUsers] = useState<User[]>([]);
  const [creating, setCreating] = useState(false);
  const [secret, setSecret] = useState<{ email: string; password: string } | null>(null);
  const load = () => api.users().then(setUsers).catch((e) => useStore.getState().log("error", e.message, true));
  useEffect(() => void load(), []);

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
          <h1 className="text-2xl font-semibold tracking-tight">Users</h1>
          <p className="text-sm text-slate-500">Customers only see their own drones, missions and detections.</p>
        </div>
        <button className={`${btn.primary} flex items-center gap-2`} onClick={() => setCreating(true)}><Plus className="h-4 w-4" /> New user</button>
      </div>
      <div className="overflow-hidden rounded-2xl bg-white shadow-sm ring-1 ring-slate-200">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-500">
            <tr><th className="px-4 py-3">User</th><th>Role</th><th>Drones</th><th>Missions</th><th>Last sign-in</th><th>Status</th><th /></tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {users.map((u) => (
              <tr key={u.id} className={u.active ? "" : "opacity-50"}>
                <td className="px-4 py-3"><div className="font-medium">{u.name}</div><div className="text-xs text-slate-500">{u.email}</div></td>
                <td>
                  <select value={u.role} disabled={u.id === me?.id} onChange={(e) => act(() => api.updateUser(u.id, { role: e.target.value as User["role"] }))}
                    className="rounded-md border border-slate-200 px-2 py-1 text-xs">
                    <option value="customer">customer</option><option value="admin">admin</option>
                  </select>
                </td>
                <td>{u.drones ?? 0}</td>
                <td>{u.missions ?? 0}</td>
                <td className="text-xs text-slate-500">{u.last_login_at ? fmtDateTime(u.last_login_at) : "never"}</td>
                <td><span className={`rounded-full px-2 py-0.5 text-xs font-medium ${u.active ? "bg-emerald-100 text-emerald-700" : "bg-slate-200 text-slate-600"}`}>{u.active ? "active" : "disabled"}</span></td>
                <td className="space-x-1 pr-4 text-right">
                  <button className={btn.small} onClick={() => act(async () => { const r = await api.resetPassword(u.id); setSecret({ email: u.email, password: r.temporary_password! }); })}>Reset password</button>
                  {u.id !== me?.id && (
                    <button className={u.active ? btn.danger : btn.small} onClick={() => act(() => api.updateUser(u.id, { active: !u.active }))}>{u.active ? "Disable" : "Enable"}</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {creating && <NewUser onClose={() => setCreating(false)} onCreated={(u, pw) => { setCreating(false); void load(); if (pw) setSecret({ email: u.email, password: pw }); }} />}
      {secret && (
        <Modal title="Temporary password" onClose={() => setSecret(null)}>
          <div className="space-y-3">
            <p className="text-sm text-slate-600">Give it to <b>{secret.email}</b>. It is shown only once; they can change it from the account menu.</p>
            <CopyBox label="Password" value={secret.password} />
            <div className="flex justify-end"><button className={btn.primary} onClick={() => setSecret(null)}>Done</button></div>
          </div>
        </Modal>
      )}
    </div>
  );
}

function NewUser({ onClose, onCreated }: { onClose: () => void; onCreated: (u: User, temp: string | null) => void }) {
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [role, setRole] = useState("customer");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const u = await api.createUser({ email, name, role, password: password || undefined });
      onCreated(u, u.temporary_password ?? null);
    } catch (err) {
      setError((err as Error).message);
    }
  };
  return (
    <Modal title="New user" onClose={onClose}>
      <form onSubmit={submit} className="space-y-3">
        <Field label="E-mail" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoFocus />
        <Field label="Name" value={name} onChange={(e) => setName(e.target.value)} />
        <label className="block text-sm"><span className="font-medium text-slate-700">Role</span>
          <select value={role} onChange={(e) => setRole(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm">
            <option value="customer">Customer</option><option value="admin">Administrator</option>
          </select>
        </label>
        <Field label="Password" type="password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} hint="Leave empty to generate a temporary password." />
        <ErrorLine error={error} />
        <div className="flex justify-end gap-2"><button type="button" className={btn.ghost} onClick={onClose}>Cancel</button><button className={btn.primary}>Create</button></div>
      </form>
    </Modal>
  );
}
