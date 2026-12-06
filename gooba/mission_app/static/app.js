// All text coming from users or the server is placed with textContent, never innerHTML.
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.filter((k) => k !== null && k !== undefined && k !== false));
  return n;
};
const row = (k, v) => el("div", { className: "row" }, el("span", { textContent: k }), el("span", { textContent: v }));
const badge = (s) => el("span", { className: "badge " + s, textContent: s.replace("_", " ") });
const when = (t) => (t ? new Date(t * 1000).toLocaleString() : "-");
const money = (v) => `${Math.round(v).toLocaleString()} ${me.currency}`;

let me = null, map = null, layer = null, draft = [], quote = null, selected = null, missions = [], timer = null, busy = false;

async function api(path, body) {
  const r = await fetch("/api/" + path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json", "X-App": "1" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (r.status === 401 && path !== "login") showLogin();
  if (!r.ok) throw new Error(data.error || "Error");
  return data;
}

function showLogin() {
  clearInterval(timer);
  $("app").hidden = true;
  $("login").hidden = false;
}

$("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("login-error").textContent = "";
  try {
    await api("login", { user: $("user").value, password: $("password").value });
    $("password").value = "";
    await start();
  } catch (err) { $("login-error").textContent = err.message; }
});
$("logout").onclick = async () => { await api("logout", {}); location.reload(); };

async function start() {
  me = await api("me");
  $("login").hidden = true;
  $("app").hidden = false;
  $("who").textContent = `${me.user} (${me.role === "admin" ? "administrator" : "client"})`;
  const tabs = [["missions", me.role === "admin" ? "Operations" : "My surveys"], ["vehicle", "Vehicle"]];
  if (me.role === "admin") tabs.push(["business", "Business"], ["learning", "Learning"]);
  $("tabs").replaceChildren(...tabs.map(([id, label], i) =>
    el("button", { textContent: label, id: "nav-" + id, className: i ? "" : "on", onclick: () => openTab(id) })));
  if (!map) {
    map = L.map("map").setView([36.89, 10.372], 15);
    L.tileLayer(me.tiles, { maxZoom: 18, attribution: "&copy; " + me.tiles_by + " · depth: EMODnet Bathymetry" }).addTo(map);
    layer = L.layerGroup().addTo(map);
    map.on("click", (e) => {
      if (me.role !== "buyer" || selected !== null || draft.length >= 40) return;
      draft.push([e.latlng.lat, e.latlng.lng]);
      quote = null;
      renderPanel();
      drawDraft();
    });
  }
  await refresh(true);
  timer = setInterval(() => refresh(false), 1500);
}

function openTab(id) {
  for (const t of ["missions", "vehicle", "business", "learning"]) {
    $("tab-" + t).hidden = t !== id;
    $("nav-" + t)?.classList.toggle("on", t === id);
  }
  if (id === "missions") map.invalidateSize();
  if (id === "vehicle") import("./vehicle.js").then((v) => v.show($("scene"), $("parts"), me));
  if (id === "business") renderBusiness();
  if (id === "learning") renderLearning();
}

async function refresh(first) {
  if (busy) return;
  busy = true;
  try {
    const fresh = await api("missions");
    const changed = JSON.stringify(fresh) !== JSON.stringify(missions);
    missions = fresh;
    if (first || changed) renderPanel();
    if (selected !== null) await renderDetail();
    else if (me.role === "admin") await renderFleet();
    else if (first) $("detail").replaceChildren(help());
  } catch (err) { console.log("refresh:", err.message); }
  busy = false;
}

const help = () => el("div", { className: "card" },
  el("h2", { textContent: "How it works" }),
  el("p", { textContent: "1. Click the sea to mark the corners of the area to scan." }),
  el("p", { textContent: "2. Choose the number of drones and get an estimate." }),
  el("p", { textContent: "3. Send the request. An operator approves it before any drone leaves." }));

function drawDraft() {
  layer.clearLayers();
  draft.forEach((p) => L.circleMarker(p, { radius: 4 }).addTo(layer));
  if (draft.length > 2) L.polygon(draft, { color: "#0b6e99" }).addTo(layer);
  else if (draft.length === 2) L.polyline(draft).addTo(layer);
  if (quote) quote.paths.forEach((p) => L.polyline(p, { color: "#f08c00", weight: 1, opacity: 0.45 }).addTo(layer));
}

let form = { drones: 2, name: "" };

function renderPanel() {
  const kids = [];
  if (me.role === "buyer") {
    const drones = el("input", { type: "number", min: 1, max: me.max_drones, value: form.drones,
      oninput: (e) => { form.drones = Number(e.target.value); quote = null; } });
    const error = el("p", { className: "error" });
    const estimate = el("button", { className: "primary", textContent: "Get estimate", disabled: draft.length < 3,
      onclick: async () => {
        estimate.disabled = true;
        error.textContent = "Looking up the water depth...";
        try { quote = await api("quote", { polygon: draft, drones: form.drones }); renderPanel(); drawDraft(); }
        catch (err) { error.textContent = err.message; estimate.disabled = false; }
      } });
    const card = el("div", { className: "card" },
      el("h2", { textContent: "New survey" }),
      el("p", { className: "muted", textContent: `${draft.length} corner(s) marked on the map` }),
      el("label", {}, `Number of drones (1 to ${me.max_drones})`, drones),
      el("div", { className: "actions" }, estimate,
        el("button", { textContent: "Clear area", onclick: () => { draft = []; quote = null; selected = null; renderPanel(); drawDraft(); } })),
      error);
    kids.push(card);
    if (quote) {
      const name = el("input", { maxLength: 60, placeholder: "e.g. Harbour entrance", value: form.name, oninput: (e) => (form.name = e.target.value) });
      kids.push(el("div", { className: "card" },
        el("h2", { textContent: "Estimate" }),
        el("div", { className: "price", textContent: money(quote.price) }),
        row("Area", `${quote.area_ha} ha`), row("Deepest point", `${quote.depth_m} m`),
        row("Distance to cover", `${(quote.track_m / 1000).toFixed(1)} km`), row("Time on site", `${quote.mission_hours} h`),
        row("Dives per drone", String(quote.dives_per_drone)),
        el("p", { className: "small muted", textContent: "Depth: " + quote.depth_source }),
        el("label", {}, "Name of this survey", name),
        el("button", { className: "primary", textContent: "Request this mission", onclick: async () => {
          try {
            const made = await api("missions", { polygon: draft, drones: form.drones, name: form.name });
            draft = []; quote = null; form.name = ""; selected = made.id;
            await refresh(true);
          } catch (err) { error.textContent = err.message; }
        } })));
    }
  }
  kids.push(el("h2", { textContent: me.role === "admin" ? "Requests and missions" : "My requests" }));
  if (!missions.length) kids.push(el("p", { className: "muted", textContent: "Nothing yet." }));
  for (const m of missions) {
    kids.push(el("div", { className: "card item" + (m.id === selected ? " on" : ""), onclick: () => select(m.id) },
      el("div", { className: "row" }, el("strong", { textContent: `#${m.id} ${m.name}` }), badge(m.status)),
      row(me.role === "admin" ? "Client" : "Requested", me.role === "admin" ? m.owner : when(m.created)),
      row("Price", money(m.quote.price))));
  }
  $("panel").replaceChildren(...kids);
}

let fitted = null;

async function select(id) {
  selected = selected === id ? null : id;
  draft = []; quote = null; fitted = null; layer.clearLayers();
  $("detail").replaceChildren();
  detailKey = "";
  await refresh(true);
}

function drawMission(m) {
  layer.clearLayers();
  const area = L.polygon(m.polygon, { color: "#0b6e99", fillOpacity: 0.08 }).addTo(layer);
  m.paths.forEach((p) => L.polyline(p, { color: "#f08c00", weight: 1, opacity: 0.45 }).addTo(layer));
  for (const d of m.detections) {
    if (d.status === "dismissed") continue;
    L.circleMarker([d.lat, d.lon], { radius: 4, color: d.status === "pending" ? "#b45309" : d.cls.startsWith("animal_") ? "#177245" : "#b42318" })
      .bindTooltip(`${d.cls} ${d.conf.toFixed(2)} (${d.status})`).addTo(layer);
  }
  m.positions.forEach((p, i) => L.circleMarker(p, { radius: 8, color: "#fff", weight: 2, fillColor: "#062a40", fillOpacity: 1 })
    .bindTooltip(`Drone ${i + 1}`, { permanent: true, direction: "right" }).addTo(layer));
  if (fitted !== m.id) { map.fitBounds(area.getBounds().pad(0.4)); fitted = m.id; }
}

let detailKey = "";

async function renderDetail() {
  const m = await api("missions/" + selected);
  const key = JSON.stringify([m.id, m.status, m.progress, m.detections.map((d) => d.status)]);
  if (key === detailKey) return;
  detailKey = key;
  drawMission(m);
  const admin = me.role === "admin", q = m.quote;
  const card = el("div", { className: "card" },
    el("div", { className: "row" }, el("strong", { textContent: `#${m.id} ${m.name}` }), badge(m.status)),
    row("Client", m.owner), row("Requested", when(m.created)), row("Drones", String(q.drones)), row("Area", `${q.area_ha} ha`),
    row("Deepest point", `${q.depth_m} m`), row("Time on site", `${q.mission_hours} h`), row("Price", money(q.price)),
    admin && row("Running cost", money(q.running_cost)), admin && row("Expected return (profit)", money(q.profit)),
    row("Dispatched", when(m.dispatched)), row("Expected back", when(m.expected_return)),
    admin && row("Decided by", m.decided_by || "-"),
    el("p", { className: "small muted", textContent: "Depth: " + m.depth_source }));
  const error = el("p", { className: "error" });
  const act = (path, body) => async () => {
    try { await api(`missions/${m.id}/${path}`, body); detailKey = ""; await refresh(true); }
    catch (err) { error.textContent = err.message; }
  };
  if (admin && m.status === "requested") card.append(el("div", { className: "actions" },
    el("button", { className: "primary", textContent: "Approve", onclick: act("decision", { approve: true }) }),
    el("button", { textContent: "Reject", onclick: act("decision", { approve: false }) })));
  if (admin && (m.status === "approved" || m.status === "interrupted")) card.append(el("div", { className: "actions" },
    el("button", { className: "primary", textContent: "Send coordinates and dispatch", onclick: act("dispatch", {}) })));
  card.append(error);
  let kids = [card];

  if (m.status === "in_progress" || m.status === "completed") {
    const counts = {};
    m.detections.filter((d) => d.status !== "dismissed").forEach((d) => (counts[d.cls] = (counts[d.cls] || 0) + 1));
    kids.push(el("div", { className: "card" },
      el("h2", { textContent: m.status === "completed" ? "Findings report" : "Mission in progress (accelerated)" }),
      el("progress", { value: m.progress, max: 1 }),
      ...[["Litter", false], ["Marine life (not litter)", true]].flatMap(([title, animal]) => {
        const found = Object.entries(counts).filter(([k]) => k.startsWith("animal_") === animal).sort((a, b) => b[1] - a[1]);
        return found.length ? [el("h3", { textContent: `${title}: ${found.reduce((a, [, v]) => a + v, 0)}` }), ...found.map(([k, v]) => row(k, String(v)))] : [];
      }),
      !Object.keys(counts).length && el("p", { className: "muted", textContent: "No detections so far." }),
      el("p", { className: "small muted", textContent: "These are detections in frames, not a count of separate objects." })));
    const t = m.evaluation;
    if (admin && t && t.frames) {
      const pct = (a, b) => (b ? `${Math.round((100 * a) / b)} %` : "-");
      kids.push(el("div", { className: "card" }, el("h2", { textContent: "Model test during this mission" }),
        row("Frames checked", String(t.frames)), row("Labelled objects", String(t.objects)),
        row("Objects found (recall)", `${t.found} (${pct(t.found, t.objects)})`),
        row("Correct detections (precision)", pct(t.found, t.detections)), row("False detections", String(t.false)),
        el("p", { className: "small muted", textContent: "Test images with no near-copy in training; same class and overlap of at least 0.5; before the operator check." })));
    }
    if (admin) {
      const live = el("div", { className: "card" }, el("h2", { textContent: "Drone cameras" }),
        el("p", { className: "small muted", textContent: "Model file: " + me.model }));
      for (let i = 0; i < q.drones && m.progress > 0; i++)
        live.append(el("div", { textContent: `Drone ${i + 1}` }), el("img", { className: "frame", alt: "camera frame", src: `/image/${m.id}/drone/${i}?t=${m.progress}` }));
      const pending = m.detections.filter((d) => d.status === "pending");
      const review = el("div", { className: "card" }, el("h2", { textContent: `Operator check: ${pending.length} doubtful detection(s)` }));
      for (const d of pending.slice(0, 3)) {
        const decide = (keep) => async () => { await api(`detections/${d.id}/review`, { keep }).catch((e) => (error.textContent = e.message)); detailKey = ""; await refresh(false); };
        review.append(row(d.cls, `confidence ${d.conf.toFixed(2)}`), el("img", { className: "frame", alt: d.cls, src: `/image/${m.id}/detection/${d.id}` }),
          el("div", { className: "actions" }, el("button", { className: "primary", textContent: "Confirm", onclick: decide(true) }),
            el("button", { textContent: "Wrong", onclick: decide(false) })));
      }
      kids = [live, review, ...kids.slice(1), card];   // cameras first, details last
    }
  }
  $("detail").replaceChildren(...kids);
}

async function renderFleet() {
  const fleet = await api("fleet");
  if (selected !== null) return;
  layer.clearLayers();
  const kids = [el("h2", { textContent: "Drones at sea" })];
  if (!fleet.length) kids.push(el("p", { className: "muted", textContent: "No drone is out. Select a request to approve and dispatch it." }));
  for (const m of fleet) {
    m.paths.forEach((p) => L.polyline(p, { color: "#f08c00", weight: 1 }).addTo(layer));
    m.positions.forEach((p, i) => L.circleMarker(p, { radius: 7, color: "#062a40" }).bindTooltip(`#${m.id} drone ${i + 1}`).addTo(layer));
    kids.push(el("div", { className: "card item", onclick: () => select(m.id) },
      el("strong", { textContent: `#${m.id} ${m.name}` }), row("Client", m.owner), row("Drones out", String(m.positions.length)),
      row("Expected back", when(m.expected_return)), el("progress", { value: m.progress, max: 1 })));
  }
  $("detail").replaceChildren(...kids);
}

function renderBusiness() {
  const active = missions.filter((m) => !["rejected", "requested"].includes(m.status));
  const sum = (k) => active.reduce((a, m) => a + m.quote[k], 0);
  const vehicle = me.components.reduce((a, c) => a + c.cost, 0);
  const mean = (k, other) => (active.length ? Math.round(sum(k) / active.length) : other);
  const inputs = { price: mean("price", 3000), running: mean("running_cost", 1400), per_month: 3, drones: 2, fixed: me.fixed_per_month };
  const out = el("div");
  const compute = () => {
    const capital = vehicle * inputs.drones, margin = inputs.price - inputs.running;
    const monthly = margin * inputs.per_month - (me.maintenance_per_year * inputs.drones) / 12 - inputs.fixed;
    out.replaceChildren(
      row("Vehicles to build", money(capital)),
      row("Margin per mission", money(margin)),
      row("Missions to recover the vehicles (before maintenance)", margin > 0 ? String(Math.ceil(capital / margin)) : "never"),
      row("Result per month after maintenance and fixed costs", money(monthly)),
      row("Months to break even", monthly > 0 ? (capital / monthly).toFixed(1) : "never"),
      row("Return after one year, if every month is like this", capital > 0 ? `${Math.round(((12 * monthly - capital) / capital) * 100)} %` : "-"));
  };
  const field = (label, key) => el("label", {}, label, el("input", { type: "number", min: 0, value: inputs[key],
    oninput: (e) => { inputs[key] = Number(e.target.value); compute(); } }));
  compute();
  $("business").replaceChildren(
    el("div", { className: "tiles" },
      el("div", { className: "card" }, el("div", { className: "muted", textContent: "Accepted missions" }), el("div", { className: "price", textContent: String(active.length) })),
      el("div", { className: "card" }, el("div", { className: "muted", textContent: "Revenue quoted" }), el("div", { className: "price", textContent: money(sum("price")) })),
      el("div", { className: "card" }, el("div", { className: "muted", textContent: "Expected profit" }), el("div", { className: "price", textContent: money(sum("profit")) }))),
    el("div", { className: "card" }, el("h2", { textContent: "Break-even calculator" }),
      el("p", { className: "small muted", textContent: me.note + " Insurance, taxes, development and failed missions are not included." }),
      field("Average price per mission", "price"), field("Running cost per mission", "running"),
      field("Missions per month", "per_month"), field("Number of vehicles", "drones"), field("Fixed costs per month (salaries, premises)", "fixed"), out),
    el("div", { className: "card" }, el("h2", { textContent: "Cost of one vehicle (assumed)" }),
      el("table", {}, el("tbody", {}, ...me.components.map((c) => el("tr", {}, el("td", { textContent: c.name }), el("td", { textContent: money(c.cost) }))),
        el("tr", {}, el("th", { textContent: "Total parts" }), el("th", { textContent: money(vehicle) })))),
      row("Maintenance per vehicle per year", money(me.maintenance_per_year))));
}

let learningNote = "";

async function renderLearning() {
  const s = await api("learning");
  const act = (path, body) => async () => {
    learningNote = "";
    try { await api(path, body); } catch (err) { learningNote = err.message; }
    await renderLearning();
  };
  const kids = [el("div", { className: "card" }, el("h2", { textContent: "Learning from the operator" }),
    el("p", { textContent: "Human-verified retraining: only boxes a person judged become labels, a frame counts only when nothing is missing, " +
      `old training images are mixed back in, and a new model replaces this one only if it is better by ${s.margin} on frozen validation images.` }),
    row("Boxes confirmed", String(s.confirmed)), row("Boxes rejected", String(s.rejected)),
    row("Frames fully checked", String(s.checked_frames)), row("Frames needing annotation", String(s.needs_annotation)),
    row("Frames still to check", String(s.to_check)),
    !s.new_footage && el("p", { className: "small error", textContent: "The demo frames are TEST images: they are protected and can never be exported for training." }),
    el("div", { className: "actions" }, el("button", { textContent: "Export training set", onclick: async () => {
      const r = await api("learning/export", {});
      learningNote = r.exported ? `Exported ${r.exported} frame(s) to ${r.folder}` : `Nothing exported. ${r.reason || "No fully checked frame yet."}`;
      await renderLearning();
    } })),
    el("p", { className: "error", textContent: learningNote }))];
  if (s.frame) {
    const card = el("div", { className: "card" }, el("h2", { textContent: "Check one frame (least confident first)" }),
      el("img", { className: "frame", alt: "frame to check", src: `/image/${s.frame.mission}/frame/${s.frame.id}?t=${s.confirmed + s.rejected}` }));
    s.frame.boxes.forEach((b, i) => {
      const open = b.status === "pending" || b.status === "auto";
      card.append(el("div", { className: "row" }, el("span", { textContent: `${i + 1}. ${b.cls} (${b.conf.toFixed(2)})` }),
        open ? el("span", {}, el("button", { textContent: "Confirm", onclick: act(`detections/${b.id}/review`, { keep: true }) }), " ",
          el("button", { textContent: "Wrong", onclick: act(`detections/${b.id}/review`, { keep: false }) })) : badge(b.status === "confirmed" ? "completed" : "rejected")));
    });
    card.append(el("div", { className: "actions" },
      el("button", { className: "primary", textContent: "Nothing is missing", onclick: act(`frames/${s.frame.id}/verdict`, { complete: true }) }),
      el("button", { textContent: "An object is missing", onclick: act(`frames/${s.frame.id}/verdict`, { complete: false }) })));
    kids.push(card);
  }
  $("learning").replaceChildren(...kids);
}

api("me").then(start).catch(showLogin);
