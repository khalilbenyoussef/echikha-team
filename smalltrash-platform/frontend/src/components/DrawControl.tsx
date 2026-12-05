import { useEffect, useRef } from "react";
import { useMap } from "react-leaflet";
import L from "../lib/leaflet-setup";
import "leaflet-draw";
import type { GeoPolygon } from "../lib/types";

const STYLE = { color: "#10b981", weight: 3, fillColor: "#10b981", fillOpacity: 0.15 };

/** leaflet-draw polygon/rectangle tool. Keeps a single zone; reports it as a GeoJSON Polygon. */
export default function DrawControl({ value, onChange }: { value: GeoPolygon | null; onChange: (p: GeoPolygon | null) => void }) {
  const map = useMap();
  const group = useRef<L.FeatureGroup | null>(null);
  const last = useRef<GeoPolygon | null>(null);
  const cb = useRef(onChange);
  cb.current = onChange;

  useEffect(() => {
    const fg = new L.FeatureGroup();
    map.addLayer(fg);
    group.current = fg;
    const control = new L.Control.Draw({
      position: "topleft",
      draw: {
        // showArea: false avoids a known leaflet-draw bug ("type is not defined") under ES modules
        polygon: { allowIntersection: false, showArea: false, shapeOptions: STYLE },
        rectangle: { showArea: false, shapeOptions: STYLE } as L.DrawOptions.RectangleOptions,
        polyline: false,
        circle: false,
        circlemarker: false,
        marker: false,
      },
      edit: { featureGroup: fg, remove: true },
    });
    map.addControl(control);

    const emit = () => {
      const layers = fg.getLayers() as L.Polygon[];
      const geom = layers.length ? (layers[layers.length - 1].toGeoJSON().geometry as GeoPolygon) : null;
      last.current = geom;
      cb.current(geom);
    };
    const created = (e: L.LeafletEvent) => {
      fg.clearLayers();
      fg.addLayer((e as L.DrawEvents.Created).layer);
      emit();
    };
    map.on(L.Draw.Event.CREATED, created);
    map.on(L.Draw.Event.EDITED, emit);
    map.on(L.Draw.Event.DELETED, emit);
    return () => {
      map.off(L.Draw.Event.CREATED, created);
      map.off(L.Draw.Event.EDITED, emit);
      map.off(L.Draw.Event.DELETED, emit);
      map.removeControl(control);
      map.removeLayer(fg);
    };
  }, [map]);

  // zone set from outside (e.g. "Load demo zone"): show it as an editable layer
  useEffect(() => {
    const fg = group.current;
    if (!fg || value === last.current) return;
    fg.clearLayers();
    last.current = value;
    if (value) {
      const layer = L.polygon(value.coordinates[0].map(([lon, lat]) => [lat, lon] as [number, number]), STYLE);
      fg.addLayer(layer);
      map.fitBounds(layer.getBounds(), { padding: [60, 60], maxZoom: 19 });
    }
  }, [value, map]);

  return null;
}
