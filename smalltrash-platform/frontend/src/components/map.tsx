import type { LatLngBoundsExpression, LatLngExpression } from "leaflet";
import { useEffect, useMemo, useRef, type ReactNode } from "react";
import { CircleMarker, LayersControl, MapContainer, Marker, Polygon, Polyline, Popup, TileLayer, useMap } from "react-leaflet";
import L from "../lib/leaflet-setup";
import "leaflet.heat";
import { classColor, classLabel } from "../lib/classes";
import { fmtCoord, fmtDateTime } from "../lib/format";
import type { Detection, GeoLine, GeoPolygon, TrackPoint } from "../lib/types";

export const MAHDIA: LatLngExpression = [35.5077, 11.0604];

export function BaseMap({ children, center = MAHDIA, zoom = 17, className = "h-full w-full" }: {
  children?: ReactNode; center?: LatLngExpression; zoom?: number; className?: string;
}) {
  return (
    <MapContainer center={center} zoom={zoom} maxZoom={21} className={className} zoomControl>
      <LayersControl position="topright">
        <LayersControl.BaseLayer checked name="Satellite (Esri World Imagery)">
          <TileLayer
            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            attribution="Tiles &copy; Esri &mdash; Esri, Maxar, Earthstar Geographics, GIS User Community"
            maxNativeZoom={19}
            maxZoom={21}
          />
        </LayersControl.BaseLayer>
        <LayersControl.BaseLayer name="OpenStreetMap">
          <TileLayer
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution="&copy; OpenStreetMap contributors"
            maxNativeZoom={19}
            maxZoom={21}
          />
        </LayersControl.BaseLayer>
      </LayersControl>
      {children}
    </MapContainer>
  );
}

export const toLatLngs = (p: GeoPolygon): [number, number][] => p.coordinates[0].map(([lon, lat]) => [lat, lon]);
export const lineLatLngs = (l: GeoLine): [number, number][] => l.coordinates.map(([lon, lat]) => [lat, lon]);

/** Fit the map once per `fitKey` change. */
export function FitBounds({ bounds, fitKey }: { bounds: LatLngBoundsExpression | null; fitKey: string }) {
  const map = useMap();
  useEffect(() => {
    if (bounds) map.fitBounds(bounds, { padding: [50, 50], maxZoom: 19 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitKey, map]);
  return null;
}

export function FlyTo({ target }: { target: [number, number] | null }) {
  const map = useMap();
  useEffect(() => {
    if (target) map.flyTo(target, Math.max(map.getZoom(), 19), { duration: 0.8 });
  }, [target, map]);
  return null;
}

export function ZonePolygon({ polygon }: { polygon: GeoPolygon }) {
  return (
    <Polygon
      positions={toLatLngs(polygon)}
      pathOptions={{ color: "#34d399", weight: 2.5, dashArray: "6 6", fillColor: "#10b981", fillOpacity: 0.12 }}
    />
  );
}

export function PlannedPath({ path, dim = false }: { path: GeoLine; dim?: boolean }) {
  const pts = lineLatLngs(path);
  return (
    <>
      <Polyline positions={pts} pathOptions={{ color: dim ? "#ffffff" : "#facc15", weight: dim ? 1.5 : 3, opacity: dim ? 0.55 : 0.95, dashArray: dim ? "4 6" : undefined }} />
      {!dim &&
        pts.map((p, i) => (
          <CircleMarker key={i} center={p} radius={i === 0 || i === pts.length - 1 ? 6 : 3}
            pathOptions={{ color: "#0f172a", weight: 1, fillColor: i === 0 ? "#22c55e" : i === pts.length - 1 ? "#ef4444" : "#facc15", fillOpacity: 1 }} />
        ))}
    </>
  );
}

/** Flown track; segments replayed from an offline "track" batch are drawn in amber. */
export function FlownTrack({ points }: { points: TrackPoint[] }) {
  const segments = useMemo(() => {
    const segs: { offline: boolean; pts: [number, number][] }[] = [];
    for (const [, lat, lon, offline] of points) {
      const last = segs[segs.length - 1];
      if (!last || last.offline !== offline) {
        segs.push({ offline, pts: last ? [last.pts[last.pts.length - 1], [lat, lon]] : [[lat, lon]] });
      } else last.pts.push([lat, lon]);
    }
    return segs;
  }, [points]);
  return (
    <>
      {segments.map((s, i) => (
        <Polyline key={i} positions={s.pts}
          pathOptions={{ color: s.offline ? "#f59e0b" : "#22d3ee", weight: 4, opacity: 0.95, dashArray: s.offline ? "8 6" : undefined }} />
      ))}
    </>
  );
}

const DRONE_SVG = `
<svg viewBox="0 0 48 48" width="48" height="48" style="filter: drop-shadow(0 2px 3px rgba(0,0,0,.5))">
  <g stroke="#0f172a" stroke-width="1.5">
    <line x1="12" y1="12" x2="36" y2="36" stroke-width="4"/><line x1="36" y1="12" x2="12" y2="36" stroke-width="4"/>
    <circle cx="12" cy="12" r="7" fill="#e2e8f0" fill-opacity=".85"/><circle cx="36" cy="12" r="7" fill="#e2e8f0" fill-opacity=".85"/>
    <circle cx="12" cy="36" r="7" fill="#e2e8f0" fill-opacity=".85"/><circle cx="36" cy="36" r="7" fill="#e2e8f0" fill-opacity=".85"/>
    <rect x="17" y="17" width="14" height="14" rx="4" fill="#10b981"/>
  </g>
  <path d="M24 2 L30 13 L24 10.5 L18 13 Z" fill="#facc15" stroke="#0f172a" stroke-width="1.2"/>
</svg>`;

/** Drone icon: the marker element is created once so position changes glide (CSS transition). */
export function DroneMarker({ lat, lon, heading, offline }: { lat: number; lon: number; heading: number; offline: boolean }) {
  const ref = useRef<L.Marker>(null);
  const icon = useMemo(
    () => L.divIcon({ className: "drone-marker", iconSize: [48, 48], iconAnchor: [24, 24], html: `<div class="drone-body">${DRONE_SVG}</div>` }),
    [],
  );
  useEffect(() => {
    const el = ref.current?.getElement()?.querySelector<HTMLDivElement>(".drone-body");
    if (el) {
      el.style.transform = `rotate(${heading}deg)`;
      el.style.opacity = offline ? "0.55" : "1";
    }
  }, [heading, offline]);
  return <Marker ref={ref} position={[lat, lon]} icon={icon} zIndexOffset={1000} />;
}

export function DetectionCard({ d }: { d: Detection }) {
  return (
    <div className="text-slate-800">
      {d.image_url ? (
        <img src={d.image_url} alt={d.class} className="h-44 w-full bg-slate-200 object-cover"
          onError={(e) => { (e.target as HTMLImageElement).style.display = "none"; }} />
      ) : (
        <div className="flex h-24 items-center justify-center bg-slate-100 text-xs text-slate-400">no image</div>
      )}
      <div className="space-y-2 p-3">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-2 text-base font-semibold">
            <span className="h-3 w-3 rounded-full" style={{ background: classColor(d.class) }} />
            {classLabel(d.class)}
          </span>
          <span className="rounded-md bg-slate-900 px-2 py-0.5 text-xs font-semibold text-white">{(d.confidence * 100).toFixed(0)}%</span>
        </div>
        {d.late && (
          <div className="rounded-md bg-amber-100 px-2 py-1 text-xs font-medium text-amber-800">⏱ Received late (offline): buffered on board, sent after reconnect</div>
        )}
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          <dt className="text-slate-500">Est. size</dt><dd>{d.size_m != null ? `${d.size_m.toFixed(2)} m` : "–"}</dd>
          <dt className="text-slate-500">GPS</dt><dd className="font-mono">{fmtCoord(d.lat, d.lon)}</dd>
          <dt className="text-slate-500">Time</dt><dd>{fmtDateTime(d.ts)}</dd>
          <dt className="text-slate-500">Drone alt</dt><dd>{d.drone.alt != null ? `${d.drone.alt} m` : "–"} · seq #{d.seq}</dd>
        </dl>
      </div>
    </div>
  );
}

export function DetectionMarkers({ detections, onSelect }: { detections: Detection[]; onSelect?: (d: Detection) => void }) {
  return (
    <>
      {detections.map((d) => (
        <CircleMarker
          key={d.id}
          center={[d.lat, d.lon]}
          radius={7}
          eventHandlers={onSelect ? { click: () => onSelect(d) } : undefined}
          pathOptions={{
            color: d.late ? "#f59e0b" : "#ffffff",
            weight: d.late ? 3 : 2,
            dashArray: d.late ? "3 3" : undefined,
            fillColor: classColor(d.class),
            fillOpacity: 0.95,
          }}
        >
          {!onSelect && (
            <Popup maxWidth={280} minWidth={260}>
              <DetectionCard d={d} />
            </Popup>
          )}
        </CircleMarker>
      ))}
    </>
  );
}

export function HeatLayer({ detections }: { detections: Detection[] }) {
  const map = useMap();
  useEffect(() => {
    const pts = detections.map((d) => [d.lat, d.lon, 0.4 + 0.6 * d.confidence]);
    const layer = (L as any).heatLayer(pts, { radius: 28, blur: 20, maxZoom: 18, minOpacity: 0.35 });
    layer.addTo(map);
    return () => {
      map.removeLayer(layer);
    };
  }, [map, detections]);
  return null;
}
