import { Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import Layout from "./components/Layout";
import { isAdmin, useAuth } from "./lib/auth";
import AdminDronesPage from "./pages/admin/AdminDronesPage";
import AgendaPage from "./pages/AgendaPage";
import FleetMapPage from "./pages/admin/FleetMapPage";
import ModelsPage from "./pages/admin/ModelsPage";
import UsersPage from "./pages/admin/UsersPage";
import DetectionsPage from "./pages/DetectionsPage";
import HistoryPage from "./pages/HistoryPage";
import LivePage from "./pages/LivePage";
import LoginPage from "./pages/LoginPage";
import MyDronesPage from "./pages/MyDronesPage";
import PlanPage from "./pages/PlanPage";

function Splash() {
  return <div className="flex h-full items-center justify-center bg-slate-950 text-sm text-slate-400">Loading…</div>;
}

/** Route guard: signed in (and admin for /admin/...). */
function RequireAuth({ admin = false }: { admin?: boolean }) {
  const { user, ready } = useAuth();
  const loc = useLocation();
  if (!ready) return <Splash />;
  if (!user) return <Navigate to="/login" state={{ from: loc.pathname }} replace />;
  if (admin && !isAdmin(user)) return <Navigate to="/" replace />;
  return <Outlet />;
}

export default function App() {
  return (
    <Routes>
      <Route path="login" element={<LoginPage />} />
      <Route element={<RequireAuth />}>
        <Route element={<Layout />}>
          <Route index element={<PlanPage />} />
          <Route path="live" element={<LivePage />} />
          <Route path="live/:missionId" element={<LivePage />} />
          <Route path="detections" element={<DetectionsPage />} />
          <Route path="history" element={<HistoryPage />} />
          <Route path="agenda" element={<AgendaPage />} />
          <Route path="drones" element={<MyDronesPage />} />
          <Route path="admin" element={<RequireAuth admin />}>
            <Route index element={<Navigate to="users" replace />} />
            <Route path="users" element={<UsersPage />} />
            <Route path="models" element={<ModelsPage />} />
            <Route path="drones" element={<AdminDronesPage />} />
            <Route path="fleet" element={<FleetMapPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Route>
    </Routes>
  );
}
