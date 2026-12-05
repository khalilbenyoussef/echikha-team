import { LogIn } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { ErrorLine, Field } from "../components/Modal";
import { login, useAuth } from "../lib/auth";

export default function LoginPage() {
  const { user, ready } = useAuth();
  const nav = useNavigate();
  const from = (useLocation().state as { from?: string } | null)?.from ?? "/";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (ready && user) return <Navigate to={from} replace />;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email, password);
      nav(from, { replace: true });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex h-full items-center justify-center bg-slate-950 bg-[radial-gradient(ellipse_at_top,_#064e3b_0%,_#020617_60%)] p-6">
      <form onSubmit={submit} className="w-[380px] space-y-4 rounded-2xl bg-white p-8 shadow-2xl">
        <div className="flex items-center gap-3">
          <img src="/favicon.svg" alt="" className="h-11 w-11" />
          <div>
            <div className="text-lg font-semibold tracking-tight">SmallTrash-Net</div>
            <div className="text-xs uppercase tracking-wider text-emerald-600">Drone mission control</div>
          </div>
        </div>
        <p className="text-sm text-slate-500">Sign in to plan missions and follow your drones live.</p>
        <Field label="E-mail" type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} autoFocus />
        <Field label="Password" type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        <ErrorLine error={error} />
        <button disabled={busy} className="flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 py-2.5 text-sm font-semibold text-white shadow hover:bg-emerald-700 disabled:opacity-50">
          <LogIn className="h-4 w-4" /> {busy ? "Signing in…" : "Sign in"}
        </button>
        <p className="text-center text-xs text-slate-400">Accounts are created by your SmallTrash administrator.</p>
      </form>
    </div>
  );
}
