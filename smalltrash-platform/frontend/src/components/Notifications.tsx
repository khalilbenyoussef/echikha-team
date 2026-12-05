import { Bell, CalendarX2, Send } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../lib/api";
import { fmtDateTime } from "../lib/format";
import { useStore } from "../lib/store";
import type { AppNotification } from "../lib/types";
import { Modal } from "./Modal";

/** Bell with the unread count; opens the list of my notifications (scheduled missions sent / missed). */
export default function Notifications() {
  const tick = useStore((s) => s.notifTick);
  const [data, setData] = useState<{ unread: number; items: AppNotification[] }>({ unread: 0, items: [] });
  const [open, setOpen] = useState(false);

  useEffect(() => {
    api.notifications().then(setData).catch(() => undefined);
  }, [tick]);

  function show() {
    setOpen(true);
    if (data.unread) api.readNotifications().then(() => setData((d) => ({ ...d, unread: 0 }))).catch(() => undefined);
  }

  return (
    <>
      <button onClick={show} title="Notifications" className="relative rounded-md p-1.5 hover:bg-slate-800 hover:text-white">
        <Bell className="h-4 w-4" />
        {data.unread > 0 && (
          <span className="absolute -right-0.5 -top-0.5 flex h-4 min-w-4 items-center justify-center rounded-full bg-rose-500 px-1 text-[10px] font-bold text-white">
            {data.unread}
          </span>
        )}
      </button>
      {open && (
        <Modal title="Notifications" onClose={() => setOpen(false)} width={480}>
          {data.items.length === 0 && <p className="text-sm text-slate-500">Nothing yet. Scheduled missions report here when they are sent or missed.</p>}
          <ul className="space-y-2">
            {data.items.map((n) => (
              <li key={n.id} className={`flex gap-3 rounded-lg p-3 text-sm ring-1 ${n.kind === "missed" ? "bg-rose-50 ring-rose-200" : "bg-slate-50 ring-slate-200"}`}>
                {n.kind === "missed" ? <CalendarX2 className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" /> : <Send className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />}
                <div className="min-w-0">
                  <div className="font-medium text-slate-800">{n.title}</div>
                  <div className="text-slate-600">{n.body}</div>
                  <div className="mt-1 flex gap-3 text-xs text-slate-400">
                    {fmtDateTime(n.created_at)}
                    {n.mission_id && <Link to="/agenda" onClick={() => setOpen(false)} className="text-emerald-700 hover:underline">Agenda</Link>}
                  </div>
                </div>
              </li>
            ))}
          </ul>
        </Modal>
      )}
    </>
  );
}
