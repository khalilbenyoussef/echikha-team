import { useEffect, useMemo } from "react";
import { Tooltip } from "react-leaflet";
import ConnectionBadge from "../../components/ConnectionBadge";
import { BaseMap, DroneMarker, FitBounds } from "../../components/map";
import { api } from "../../lib/api";
import { useStore } from "../../lib/store";

export default function FleetMapPage() {
  const drones = Object.values(useStore((s) => s.drones)).sort((a, b) => a.id.localeCompare(b.id));
  useEffect(() => {
    api.drones().then(useStore.getState().setDrones).catch(() => undefined);
  }, []);
  const placed = drones.filter((d) => d.lat != null && d.lon != null);
  const bounds = useMemo(() => (placed.length ? placed.map((d) => [d.lat!, d.lon!] as [number, number]) : null), [placed.length]);

  return (
    <div className="flex flex-1 overflow-hidden">
      <div className="relative flex-1">
        <BaseMap>
          <FitBounds bounds={bounds} fitKey={String(placed.length)} />
          {placed.map((d) => (
            <DroneMarker key={d.id} lat={d.lat!} lon={d.lon!} heading={d.heading ?? 0} offline={!d.online} />
          ))}
          {placed.map((d) => (
            <Tooltip key={`t-${d.id}`} position={[d.lat!, d.lon!]} permanent direction="bottom" offset={[0, 16]}>
              {d.name || d.id}
            </Tooltip>
          ))}
        </BaseMap>
      </div>
      <div className="w-80 shrink-0 space-y-2 overflow-auto border-l border-slate-200 bg-white p-4">
        <h1 className="text-lg font-semibold">Fleet map</h1>
        <p className="text-xs text-slate-500">{drones.filter((d) => d.online).length} of {drones.length} drones online. Positions are the last known ones.</p>
        {drones.map((d) => (
          <div key={d.id} className="rounded-lg p-3 ring-1 ring-slate-200">
            <div className="flex items-center justify-between gap-2">
              <span className="truncate text-sm font-medium">{d.name || d.id}</span>
              <ConnectionBadge drone={d} compact />
            </div>
            <div className="mt-1 text-xs text-slate-500">
              {d.model?.name ?? "–"} · {d.owner ? d.owner.email : "in stock"}
              {d.battery != null && ` · ${d.battery.toFixed(0)}%`}
              {d.mode && ` · ${d.mode}`}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
