import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev server (npm run dev) proxies to the Docker stack's published ports.
const API = process.env.API_URL ?? "http://127.0.0.1:8000";
const S3 = process.env.S3_URL ?? "http://127.0.0.1:9000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          react: ["react", "react-dom", "react-router-dom", "zustand"],
          map: ["leaflet", "leaflet-draw", "leaflet.heat", "react-leaflet"],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: API },
      "/ws": { target: API.replace("http", "ws"), ws: true },
      // presigned URLs are signed for host minio:9000 -> keep that Host header
      "/s3": {
        target: S3,
        rewrite: (p) => p.replace(/^\/s3/, ""),
        headers: { host: "minio:9000" },
      },
    },
  },
});
