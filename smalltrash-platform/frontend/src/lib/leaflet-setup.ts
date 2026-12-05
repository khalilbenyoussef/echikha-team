// leaflet-draw and leaflet.heat are UMD plugins that extend the global `L`:
// expose it before they are imported (ES modules evaluate imports in order).
import L from "leaflet";

(window as unknown as { L: typeof L }).L = L;

export default L;
