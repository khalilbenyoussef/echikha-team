"""Mission platform: buyer and administrator, quotes, approval, simulated drones running our detector.

  python server.py            then open http://127.0.0.1:8080  (accounts are in data/accounts.txt)
Real: the model, the underwater frames, the detections. Simulated: the drones, their positions and the link.
"""
import argparse
import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
import sys
import threading
import time
import urllib.request
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import feedback
import planner

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MISSION_DATA") or HERE / "data")      # the tests use a throwaway folder
sys.path.insert(0, str(HERE.parent / "underwater" / "board"))       # the same detector code as on the boards
SESSION_SECONDS = 8 * 3600
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/vehicle.js": ("vehicle.js", "text/javascript"), "/style.css": ("style.css", "text/css")}


class Fail(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def match(found, truth, iou_min=0.5):
    """How many labelled objects were found: same class, overlap at least iou_min, each object counted once.
    found: [class, confidence, x1, y1, x2, y2]; truth: [class, x1, y1, x2, y2]."""
    used, hits = set(), 0
    for c, _, *a in sorted(found, key=lambda d: -d[1]):
        best, best_iou = None, iou_min
        for i, (tc, *b) in enumerate(truth):
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if i not in used and tc == c and union > 0 and inter / union >= best_iou:
                best, best_iou = i, inter / union
        if best is not None:
            used.add(best)
            hits += 1
    return hits


def frame_truth(path, width, height):
    if not path.exists():
        return None
    out = []
    for line in path.read_text().split(chr(10)):
        v = line.split()
        if len(v) == 5:
            c, cx, cy, w, h = int(v[0]), *map(float, v[1:])
            out.append([c, (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
        elif len(v) > 5:                                    # polygon
            xs, ys = [float(x) * width for x in v[1::2]], [float(y) * height for y in v[2::2]]
            out.append([int(v[0]), min(xs), min(ys), max(xs), max(ys)])
    return out


class App:
    def __init__(self, config_path):
        self.cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        local = HERE / "config.local.json"                   # private values such as the map key; not committed
        if local.exists():
            self.cfg.update(json.loads(local.read_text(encoding="utf-8")))
        (DATA / "frames").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(DATA / "app.db"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            create table if not exists users(name text primary key, role text, salt blob, hash blob);
            create table if not exists missions(id integer primary key autoincrement, owner text, name text, created real,
                status text, polygon text, quote text, depth_source text, decided_by text, dispatched real, finished real, progress real default 0);
            create table if not exists detections(id integer primary key autoincrement, mission integer, drone integer,
                step integer, cls text, conf real, lat real, lon real, frame text, status text);
        """)
        if "evaluation" not in [r["name"] for r in self.rows("pragma table_info(missions)")]:
            self.run("alter table missions add column evaluation text")
        self.run("create table if not exists frames(id integer primary key autoincrement, mission integer, drone integer, step integer, "
                 "source text, raw text, width integer, height integer, verdict text)")
        have = [r["name"] for r in self.rows("pragma table_info(detections)")]
        for column in ("frame_id integer", "x1 real", "y1 real", "x2 real", "y2 real"):
            if column.split()[0] not in have:
                self.run("alter table detections add column " + column)
        self.run("update missions set status='interrupted' where status='in_progress'")
        self.sessions, self.failures, self.depths, self.asked = {}, {}, {}, {}
        self.detector, self.detector_error = None, None
        self.model_lock = threading.Lock()
        self._accounts()

    # ---------------- storage and accounts
    def run(self, sql, *args):
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    def rows(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    @staticmethod
    def _hash(password, salt):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)

    def _accounts(self):
        if self.rows("select 1 from users"):
            return
        lines = ["Demo accounts for this computer only. Delete data/ to create new ones.", ""]
        for name, role in (("buyer", "buyer"), ("admin", "admin")):
            password, salt = secrets.token_urlsafe(9), secrets.token_bytes(16)
            self.run("insert into users values(?,?,?,?)", name, role, salt, self._hash(password, salt))
            lines.append(f"{name} {password}")
        (DATA / "accounts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def login(self, name, password, ip):
        with self.lock:
            count, until = self.failures.get(ip, (0, 0))
            if time.time() >= until:
                count = 0
            if count >= 5:
                raise Fail(429, "Too many attempts. Wait half a minute.")
            self.failures[ip] = (count + 1, time.time() + 30)
        user = self.rows("select * from users where name=?", name)
        salt = user[0]["salt"] if user else b"x" * 16
        digest = self._hash(password, salt)
        if not user or not hmac.compare_digest(digest, user[0]["hash"]):
            raise Fail(401, "Wrong user name or password.")
        self.failures.pop(ip, None)
        token = secrets.token_urlsafe(32)
        self.sessions[token] = (name, user[0]["role"], time.time() + SESSION_SECONDS)
        return token

    # ---------------- depth and quotes
    def depth_at(self, lat, lon):
        """Metres of water (EMODnet, coarse grid). Negative or about zero means land. None if the service fails."""
        key = (round(lat, 4), round(lon, 4))
        if key not in self.depths:
            url = f"https://rest.emodnet-bathymetry.eu/depth_sample?geom=POINT({key[1]}%20{key[0]})"
            try:
                with urllib.request.urlopen(url, timeout=8) as r:
                    body = r.read(10_000)
                self.depths[key] = -float(json.loads(body)["avg"]) if body.strip() else 0.0
            except (OSError, ValueError, KeyError, TypeError):
                return None
        return self.depths[key]

    def quote(self, polygon, drones):
        checked = planner._check_polygon(polygon)
        if not isinstance(drones, int) or isinstance(drones, bool) or not 1 <= drones <= self.cfg["max_drones"]:
            raise Fail(400, f"Choose between 1 and {self.cfg['max_drones']} drones.")
        try:
            planner.quote(checked, drones, 1.0, self.cfg)    # refuse a bad area before asking the depth service
        except ValueError as e:
            raise Fail(400, str(e))
        if len(self.depths) > 10_000:
            self.depths.clear()
        centre = [sum(p[i] for p in checked) / len(checked) for i in (0, 1)]
        samples = [self.depth_at(*p) for p in [centre] + checked[:7]]
        if any(s is None for s in samples):
            depth, source = self.cfg["assumed_depth_m"], "ASSUMED (depth service unreachable)"
        elif min(samples) <= 0.5:
            raise Fail(400, "Part of this area is on land or too shallow. Draw it fully at sea.")
        else:
            depth, source = max(samples), "EMODnet Bathymetry (coarse; estimate only, not for navigation)"
        try:
            q = planner.quote(polygon, drones, depth, self.cfg)
        except ValueError as e:
            raise Fail(400, str(e))
        return q, source, checked

    # ---------------- detector and simulation
    def load_detector(self):
        with self.model_lock:
            if self.detector is None and self.detector_error is None:
                try:
                    from board_bench import Ort
                    self.detector = Ort(str((HERE / self.cfg["model"]).resolve()), False)
                except Exception as e:                       # shown to the administrator, never hidden
                    self.detector_error = f"{type(e).__name__}: {e}"
        if self.detector is None:
            raise Fail(500, "The model could not be loaded: " + self.detector_error)
        return self.detector

    def dispatch(self, mission_id, admin):
        self.load_detector()
        frames = sorted((HERE / self.cfg["frames"]).glob("*.jpg"))
        if not frames:
            raise Fail(500, "No underwater frames found.")
        with self.lock:
            cur = self.run("update missions set status='in_progress', dispatched=?, finished=null, progress=0, decided_by=? "
                           "where id=? and status in ('approved','interrupted')", time.time(), admin, mission_id)
            if cur.rowcount != 1:
                raise Fail(409, "Only an approved mission can be dispatched.")
            self.run("delete from detections where mission=?", mission_id)
            self.run("delete from frames where mission=?", mission_id)
        threading.Thread(target=self.simulate, args=(mission_id, frames), daemon=True).start()

    def simulate(self, mission_id, frames):
        import cv2
        try:
            quote = json.loads(self.rows("select quote from missions where id=?", mission_id)[0]["quote"])
            steps = self.cfg["sim_steps"]
            rng_start = int(hashlib.sha256(str(mission_id).encode()).hexdigest(), 16) % len(frames)
            n = 0
            score = {"frames": 0, "objects": 0, "found": 0, "detections": 0, "false": 0}
            labels = HERE / self.cfg["frame_labels"]
            for step in range(steps):
                started = time.time()
                for drone, path in enumerate(quote["paths"]):
                    source = frames[(rng_start + n * 7) % len(frames)]
                    image = cv2.imread(str(source))
                    n += 1
                    with self.model_lock:
                        found, _ = self.detector(image, self.cfg["detect_conf"], 0.7)
                    truth = frame_truth(labels / (source.stem + ".txt"), image.shape[1], image.shape[0])
                    if truth is not None:                    # test the model inside the mission, on every box it reports
                        hits = match(found, truth)
                        for key, value in (("frames", 1), ("objects", len(truth)), ("found", hits), ("detections", len(found)), ("false", len(found) - hits)):
                            score[key] += value
                    found = found[:20]
                    lat, lon = planner.position(path, step / max(steps - 1, 1))
                    frame_id = None
                    if found:
                        raw = f"raw_m{mission_id}_d{drone}_s{step}.jpg"
                        cv2.imwrite(str(DATA / "frames" / raw), image)       # without boxes: this is what could be learned from
                        frame_id = self.run("insert into frames(mission,drone,step,source,raw,width,height) values(?,?,?,?,?,?,?)",
                                            mission_id, drone, step, source.name, raw, image.shape[1], image.shape[0]).lastrowid
                    k = max(1.0, image.shape[1] / 640)       # readable when the frame is shown small
                    for c, conf, x1, y1, x2, y2 in found:
                        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 190, 255), int(2 * k))
                        cv2.putText(image, f"{self.cfg['classes'][c]} {conf:.2f}", (int(x1), max(int(14 * k), int(y1) - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (0, 255, 255), int(2 * k))
                    name = f"m{mission_id}_d{drone}.jpg"
                    if found:
                        name = f"m{mission_id}_d{drone}_s{step}.jpg"
                        cv2.imwrite(str(DATA / "frames" / name), image)
                    cv2.imwrite(str(DATA / "frames" / f"m{mission_id}_d{drone}.jpg"), image)
                    for c, conf, x1, y1, x2, y2 in found:
                        self.run("insert into detections(mission,drone,step,cls,conf,lat,lon,frame,status,frame_id,x1,y1,x2,y2) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                 mission_id, drone, step, self.cfg["classes"][c], conf, lat, lon, name,
                                 "auto" if conf >= self.cfg["review_below"] else "pending", frame_id, x1, y1, x2, y2)
                self.run("update missions set progress=?, evaluation=? where id=?", (step + 1) / steps, json.dumps(score), mission_id)
                time.sleep(max(0.0, self.cfg["sim_step_seconds"] - (time.time() - started)))
            self.run("update missions set status='completed', finished=? where id=?", time.time(), mission_id)
        except Exception as e:
            print("simulation failed:", type(e).__name__, e, flush=True)
            self.run("update missions set status='interrupted' where id=?", mission_id)

    # ---------------- views
    def mission_view(self, m, role, full=False):
        quote = json.loads(m["quote"])
        out = {k: m[k] for k in ("id", "owner", "name", "created", "status", "dispatched", "finished", "progress", "depth_source", "decided_by")}
        keys = ["area_ha", "drones", "depth_m", "mission_hours", "price", "currency", "dives_per_drone", "track_m"]
        if role == "admin":
            keys += ["running_cost", "profit"]              # the buyer never sees our margin
        out["quote"] = {k: quote[k] for k in keys}
        if role == "admin" and m["evaluation"]:
            out["evaluation"] = json.loads(m["evaluation"])
        out["expected_return"] = m["dispatched"] + quote["mission_hours"] * 3600 if m["dispatched"] else None
        if full:
            out["polygon"], out["paths"] = json.loads(m["polygon"]), quote["paths"]
            out["positions"] = [planner.position(p, m["progress"]) for p in quote["paths"]] if m["dispatched"] else []
            dets = self.rows("select id,drone,step,cls,conf,lat,lon,status from detections where mission=? order by id", m["id"])
            if role != "admin":                             # the buyer gets only checked or confident findings
                dets = [d for d in dets if d["status"] in ("auto", "confirmed")]
            out["detections"] = dets
        return out

    def mission(self, mission_id, user, role):
        found = self.rows("select * from missions where id=?", mission_id)
        if not found or (role != "admin" and found[0]["owner"] != user):
            raise Fail(404, "No such mission.")
        return found[0]

    # ---------------- API
    def throttle(self, user, limit=20):
        with self.lock:
            now = time.time()
            recent = [t for t in self.asked.get(user, []) if now - t < 60]
            if len(recent) >= limit:
                raise Fail(429, "Too many estimates. Wait a minute.")
            self.asked[user] = recent + [now]

    def api(self, method, parts, body, user, role):
        admin = role == "admin"
        if method == "POST" and parts in (["quote"], ["missions"]):
            self.throttle(user)
        if method == "GET" and parts == ["me"]:
            tiles = (f"https://api.tomtom.com/map/1/tile/basic/main/{{z}}/{{x}}/{{y}}.png?key={self.cfg['tomtom_key']}"
                     if self.cfg["tomtom_key"] else "https://tile.openstreetmap.org/{z}/{x}/{y}.png")
            private = {} if admin else {"maintenance_per_year": None, "fixed_per_month": None}
            return {**{"user": user, "role": role, "tiles": tiles, "tiles_by": "TomTom" if self.cfg["tomtom_key"] else "OpenStreetMap",
                    "max_drones": self.cfg["max_drones"], "components": self.cfg["components"], "currency": self.cfg["currency"],
                    "maintenance_per_year": self.cfg["maintenance_per_year"], "fixed_per_month": self.cfg["fixed_per_month"], "note": self.cfg["note"],
                    "model": Path(self.cfg["model"]).name}, **private}
        if method == "POST" and parts == ["quote"]:
            q, source, _ = self.quote(body.get("polygon"), body.get("drones"))
            if not admin:
                q.pop("running_cost"), q.pop("profit")
            return {**q, "depth_source": source}
        if method == "GET" and parts == ["missions"]:
            sql, args = ("select * from missions order by id desc", ()) if admin else ("select * from missions where owner=? order by id desc", (user,))
            return [self.mission_view(m, role) for m in self.rows(sql, *args)]
        if method == "POST" and parts == ["missions"]:
            name = str(body.get("name") or "").strip()[:60] or "Survey"
            if len(self.rows("select 1 from missions where owner=? and status='requested'", user)) >= 10:
                raise Fail(429, "You already have 10 requests waiting.")
            q, source, polygon = self.quote(body.get("polygon"), body.get("drones"))   # priced again here, never trusted from the page
            cur = self.run("insert into missions(owner,name,created,status,polygon,quote,depth_source) values(?,?,?,?,?,?,?)",
                           user, name, time.time(), "requested", json.dumps(polygon), json.dumps(q), source)
            return {"id": cur.lastrowid}
        if len(parts) >= 2 and parts[0] == "missions" and parts[1].isdigit():
            m = self.mission(int(parts[1]), user, role)
            if method == "GET" and len(parts) == 2:
                return self.mission_view(m, role, full=True)
            if method == "POST" and admin and parts[2:] == ["decision"]:
                status = "approved" if body.get("approve") is True else "rejected"
                cur = self.run("update missions set status=?, decided_by=? where id=? and status='requested'", status, user, m["id"])
                if cur.rowcount != 1:
                    raise Fail(409, "This request was already decided.")
                return {"status": status}
            if method == "POST" and admin and parts[2:] == ["dispatch"]:
                self.dispatch(m["id"], user)
                return {"status": "in_progress"}
        if method == "POST" and admin and len(parts) == 3 and parts[0] == "detections" and parts[1].isdigit() and parts[2] == "review":
            status = "confirmed" if body.get("keep") is True else "dismissed"
            cur = self.run("update detections set status=? where id=? and status in ('pending','auto')", status, int(parts[1]))
            if cur.rowcount != 1:
                raise Fail(409, "Already reviewed.")
            return {"status": status}
        if method == "GET" and admin and parts == ["learning"]:
            return self.learning()
        if method == "POST" and admin and len(parts) == 3 and parts[0] == "frames" and parts[1].isdigit() and parts[2] == "verdict":
            complete = body.get("complete") is True
            with self.lock:
                if complete and self.rows("select 1 from detections where frame_id=? and status in ('pending','auto')", int(parts[1])):
                    raise Fail(409, "Judge every box of this frame first.")
                cur = self.run("update frames set verdict=? where id=? and verdict is null", "complete" if complete else "missing", int(parts[1]))
            if cur.rowcount != 1:
                raise Fail(409, "This frame was already checked.")
            return {"ok": True}
        if method == "POST" and admin and parts == ["learning", "export"]:
            with self.lock:
                return feedback.export(self.db, DATA / "frames", DATA / "feedback_set", self.cfg["classes"], self.cfg["frames_are_new_footage"] is True)
        if method == "GET" and admin and parts == ["fleet"]:
            out = []
            for m in self.rows("select * from missions where status='in_progress'"):
                v = self.mission_view(m, role, full=True)
                out.append({k: v[k] for k in ("id", "owner", "name", "progress", "positions", "expected_return", "paths")})
            return out
        raise Fail(404, "Not found.")

    def learning(self):
        count = lambda sql: self.rows(sql)[0]["n"]
        with self.lock:
            usable = len(feedback.usable_frames(self.db))
        out = {"confirmed": count("select count(*) n from detections where status='confirmed'"),
               "rejected": count("select count(*) n from detections where status='dismissed'"),
               "checked_frames": usable,
               "needs_annotation": count("select count(*) n from frames where verdict='missing'"),
               "to_check": count("select count(*) n from frames where verdict is null"),
               "new_footage": self.cfg["frames_are_new_footage"] is True, "margin": feedback.MARGIN, "frame": None}
        # least confident first: that is where a person's judgement tells the model the most
        nxt = self.rows("select f.id, f.mission, min(d.conf) c from frames f join detections d on d.frame_id=f.id "
                        "where f.verdict is null group by f.id order by c limit 1")
        if nxt:
            out["frame"] = {"id": nxt[0]["id"], "mission": nxt[0]["mission"],
                            "boxes": self.rows("select id,cls,conf,status from detections where frame_id=? order by id", nxt[0]["id"])}
        return out

    def image(self, parts, user, role):
        """/image/<mission>/drone/<n>  or  /image/<mission>/detection/<id>. Administrator only."""
        if len(parts) != 3 or not (parts[0].isdigit() and parts[2].isdigit()):
            raise Fail(404, "Not found.")
        if role != "admin":                                 # saved frames show unchecked boxes too
            raise Fail(404, "Not found.")
        m = self.mission(int(parts[0]), user, role)
        if parts[1] == "frame":                             # the untouched frame with numbered boxes, for checking
            f = self.rows("select raw from frames where id=? and mission=?", int(parts[2]), m["id"])
            if not f:
                raise Fail(404, "Not found.")
            import cv2
            picture = cv2.imread(str(DATA / "frames" / f[0]["raw"]))
            k = max(1.0, picture.shape[1] / 640)
            placed = []
            for i, d in enumerate(self.rows("select x1,y1,x2,y2,status from detections where frame_id=? order by id", int(parts[2])), 1):
                colour = {"confirmed": (60, 200, 60), "dismissed": (60, 60, 220)}.get(d["status"], (0, 190, 255))
                cv2.rectangle(picture, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), colour, int(2 * k))
                near = sum(abs(d["x1"] - x) < 25 * k and abs(d["y1"] - y) < 25 * k for x, y in placed)    # same corner: side by side
                placed.append((d["x1"], d["y1"]))
                cv2.putText(picture, str(i), (int(d["x1"] + 4 + near * 24 * k), int(d["y1"] + 22 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * k, colour, int(2 * k))
            return cv2.imencode(".jpg", picture)[1].tobytes()
        if parts[1] == "drone":
            path = DATA / "frames" / f"m{m['id']}_d{int(parts[2])}.jpg"
        else:
            d = self.rows("select frame,status from detections where id=? and mission=?", int(parts[2]), m["id"])
            if not d:
                raise Fail(404, "Not found.")
            path = DATA / "frames" / d[0]["frame"]
        if not path.exists():
            raise Fail(404, "No picture yet.")
        return path.read_bytes()


class Handler(BaseHTTPRequestHandler):
    app = None
    server_version = "mission"
    timeout = 15               # a client that stops sending is dropped

    def log_message(self, *args):
        pass

    def send(self, status, body, kind="application/json", cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind != "image/jpeg" else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")     # map servers need the origin only
        self.send_header("Cache-Control", "no-store")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)

    def session(self):
        jar = SimpleCookie(self.headers.get("Cookie", ""))
        token = jar["session"].value if "session" in jar else ""
        found = self.app.sessions.get(token)
        if not found or found[2] < time.time():
            raise Fail(401, "Please sign in.")
        return token, found[0], found[1]

    def handle_request(self, method):
        try:
            # only answer to the names this server is meant to be reached by (stops DNS rebinding)
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if self.server.server_address[0] == "127.0.0.1" and host not in ("127.0.0.1", "localhost"):
                raise Fail(403, "Unknown host.")
            path = self.path.split("?", 1)[0]
            if method == "GET" and path in STATIC:
                name, kind = STATIC[path]
                return self.send(200, (HERE / "static" / name).read_bytes(), kind)
            parts = [p for p in path.split("/") if p]
            body = {}
            if method == "POST":
                if self.headers.get("X-App") != "1":       # a plain cross-site form cannot set this header
                    raise Fail(403, "Request refused.")
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 <= size <= 100_000:
                    raise Fail(413, "Request too large.")
                body = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(body, dict):
                    raise Fail(400, "Bad request.")
            if method == "POST" and path == "/api/login":
                token = self.app.login(str(body.get("user", ""))[:40], str(body.get("password", ""))[:200], self.client_address[0])
                return self.send(200, b"{}", cookie=f"session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_SECONDS}")
            token, user, role = self.session()
            if method == "POST" and path == "/api/logout":
                self.app.sessions.pop(token, None)
                return self.send(200, b"{}", cookie="session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")
            if parts[:1] == ["api"]:
                return self.send(200, json.dumps(self.app.api(method, parts[1:], body, user, role)).encode())
            if method == "GET" and parts[:1] == ["image"]:
                return self.send(200, self.app.image(parts[1:], user, role), "image/jpeg")
            raise Fail(404, "Not found.")
        except Fail as e:
            self.send(e.status, json.dumps({"error": e.message}).encode())
        except (ValueError, UnicodeDecodeError):
            self.send(400, b'{"error": "Bad request."}')
        except Exception as e:
            print("error:", type(e).__name__, e, flush=True)
            self.send(500, b'{"error": "Server error."}')

    def do_GET(self):
        self.handle_request("GET")

    def do_POST(self):
        self.handle_request("POST")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 shares it on the local network, without encryption")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    a = ap.parse_args()
    Handler.app = App(a.config)
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"http://{a.host}:{a.port}   accounts: {DATA / 'accounts.txt'}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
