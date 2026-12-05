import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import DetectionsPage from "./pages/DetectionsPage";
import HistoryPage from "./pages/HistoryPage";
import LivePage from "./pages/LivePage";
import PlanPage from "./pages/PlanPage";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<PlanPage />} />
        <Route path="live" element={<LivePage />} />
        <Route path="live/:missionId" element={<LivePage />} />
        <Route path="detections" element={<DetectionsPage />} />
        <Route path="history" element={<HistoryPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
