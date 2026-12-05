import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import "./index.css";
import { onSessionChange, refresh } from "./lib/auth";
import { startLive, stopLive } from "./lib/store";

// live updates only while signed in; restore the session from the refresh cookie on load
onSessionChange((signedIn) => (signedIn ? startLive() : stopLive()));
void refresh();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
