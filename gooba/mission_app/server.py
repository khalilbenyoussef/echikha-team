"""Mission platform: buyer and administrator, quotes, approval, simulated drones running our detector.

  python server.py            then open http://127.0.0.1:8080  (accounts are in data/accounts.txt)
Real: the model, the underwater frames, the detections. Simulated: the drones, their positions and the link.
"""
import argparse
import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import socket
import sqlite3
import sys
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import planner

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MISSION_DATA") or HERE / "data")      # the tests use a throwaway folder
sys.path.insert(0, str(HERE.parent / "underwater" / "board"))       # the same detector code as on the boards
SESSION_SECONDS = 8 * 3600
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/vehicle.js": ("vehicle.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
# prototype devices (ESP32 / Jetson bridge / simulator): kept in memory only
MAX_DEVICES, TRACK_POINTS, DETECTIONS_KEPT, IMAGES_KEPT, IMAGE_BYTES = 8, 500, 200, 50, 60_000
DEVICE_ID = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_lan = {"at": 0.0, "ips": set()}


def lan_addresses(refresh=False):
    """IPv4 addresses of this computer (looked up again at most every 5 s, so a network change needs no restart)."""
    if not _lan["at"] or (refresh and time.time() - _lan["at"] > 5):
        ips = set()
        try:
            ips.update(info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
        except OSError:
            pass
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))             # picks the outgoing interface; sends nothing
                ips.add(s.getsockname()[0])
        except OSError:
            pass
        _lan.update(at=time.time(), ips={ip for ip in ips if not ip.startswith("127.")})
    return _lan["ips"]


def number(body, key, lo, hi, wrap=None, required=False):
    """A finite number clamped to [lo, hi] (or wrapped modulo wrap); None when absent. Anything else: 400."""
    v = body.get(key)
    if v is None:
        if required:
            raise Fail(400, f"{key} is required.")
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise Fail(400, f"{key} must be a number.")
    v = float(v) % wrap if wrap else float(v)
    return round(min(max(v, lo), hi), 3)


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
        self.run("update missions set status='interrupted' where status='in_progress'")
        self.sessions, self.failures, self.depths, self.asked = {}, {}, {}, {}
        self.detector, self.detector_error = None, None
        self.model_lock = threading.Lock()
        self.device_key = os.environ.get("DEVICE_KEY", "")   # empty: the device endpoints are off
        self.devices, self.device_seq, self.device_lock = {}, 0, threading.Lock()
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
                    for c, conf, *_ in found:
                        self.run("insert into detections(mission,drone,step,cls,conf,lat,lon,frame,status) values(?,?,?,?,?,?,?,?,?)",
                                 mission_id, drone, step, self.cfg["classes"][c], conf, lat, lon, name,
                                 "auto" if conf >= self.cfg["review_below"] else "pending")
                self.run("update missions set progress=?, evaluation=? where id=?", (step + 1) / steps, json.dumps(score), mission_id)
                time.sleep(max(0.0, self.cfg["sim_step_seconds"] - (time.time() - started)))
            self.run("update missions set status='completed', finished=? where id=?", time.time(), mission_id)
        except Exception as e:
            print("simulation failed:", type(e).__name__, e, flush=True)
            self.run("update missions set status='interrupted' where id=?", mission_id)

    # ---------------- prototype devices
    def device_post(self, kind, body, key, ip):
        """POST /api/device/telemetry or /api/device/detection, authenticated by the X-Device-Key header."""
        if not self.device_key:
            raise Fail(404, "Device input is off: start the server with DEVICE_KEY set.")
        if kind not in ("telemetry", "detection"):
            raise Fail(404, "Not found.")
        slot = "device " + ip
        with self.lock:
            count, until = self.failures.get(slot, (0, 0))
            if time.time() >= until:
                count = 0
            if count >= 5:
                raise Fail(429, "Too many wrong device keys. Wait half a minute.")
            if not key or not hmac.compare_digest(hashlib.sha256(key[:200].encode()).digest(),
                                                  hashlib.sha256(self.device_key.encode()).digest()):
                self.failures[slot] = (count + 1, time.time() + 30)
                raise Fail(401, "X-Device-Key header missing.") if not key else Fail(403, "Wrong device key.")
            self.failures.pop(slot, None)
        did = body.get("device_id")
        if not isinstance(did, str) or not DEVICE_ID.fullmatch(did):
            raise Fail(400, "device_id: 1 to 32 letters, digits, '.', '_' or '-'.")
        lat, lon = body.get("lat"), body.get("lon")
        for name, v, limit in (("lat", lat, 90), ("lon", lon, 180)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > limit:
                raise Fail(400, f"{name} must be a number between -{limit} and {limit}.")
        fix = body.get("fix", False)
        if not isinstance(fix, bool):
            raise Fail(400, "fix must be true or false.")
        now = time.time()
        rec = {"t": number(body, "t", 0, 4e9) or now, "rx": now, "lat": round(float(lat), 7), "lon": round(float(lon), 7),
               "fix": fix, "heading_deg": number(body, "heading_deg", 0, 360, wrap=360)}
        if kind == "telemetry":
            source, camera = body.get("source", "hw"), body.get("camera")
            if source not in ("sim", "hw"):
                raise Fail(400, "source must be 'sim' or 'hw'.")
            if camera is not None and camera not in ("webcam", "frames", "none"):
                raise Fail(400, "camera must be 'webcam', 'frames' or 'none'.")
            sats = number(body, "sats", 0, 64)
            rec.update(source=source, camera=camera, sats=None if sats is None else int(sats),
                       hdop=number(body, "hdop", 0, 99.9), speed_ms=number(body, "speed_ms", 0, 100),
                       roll_deg=number(body, "roll_deg", -180, 180), pitch_deg=number(body, "pitch_deg", -90, 90),
                       yaw_deg=number(body, "yaw_deg", 0, 360, wrap=360), temp_c=number(body, "temp_c", -40, 125),
                       fps=number(body, "fps", 0, 1000))
        else:
            if body.get("cls") not in self.cfg["classes"]:
                raise Fail(400, "cls must be one of the model classes.")
            box = body.get("bbox")
            if not isinstance(box, list) or len(box) != 4 or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
                raise Fail(400, "bbox must be [x, y, w, h] in pixels.")
            image = body.get("image_jpeg_b64")
            if image is not None:
                if not isinstance(image, str) or len(image) > IMAGE_BYTES * 4 // 3 + 4:
                    raise Fail(400, f"image_jpeg_b64 must be a JPEG of at most {IMAGE_BYTES // 1000} kB.")
                try:
                    image = base64.b64decode(image, validate=True)
                except ValueError:
                    raise Fail(400, "image_jpeg_b64 is not valid base64.")
                if len(image) > IMAGE_BYTES or image[:3] != b"\xff\xd8\xff":
                    raise Fail(400, f"image_jpeg_b64 must be a JPEG of at most {IMAGE_BYTES // 1000} kB.")
            rec.update(cls=body["cls"], conf=number(body, "conf", 0, 1, required=True),
                       bbox=[round(min(max(float(v), 0.0), 100_000.0), 1) for v in box])
        with self.device_lock:
            d = self.devices.get(did)
            if d is None:
                if len(self.devices) >= MAX_DEVICES:                 # forget the device heard from least recently
                    del self.devices[min(self.devices, key=lambda k: max(self.devices[k]["rx"], self.devices[k]["det_rx"]))]
                d = self.devices[did] = {"latest": None, "rx": 0.0, "det_rx": 0.0, "track": deque(maxlen=TRACK_POINTS),
                                         "detections": deque(maxlen=DETECTIONS_KEPT), "images": OrderedDict()}
            if kind == "telemetry":
                d["latest"], d["rx"] = rec, now
                if fix:                                              # a fallback position is not part of the track
                    d["track"].append([rec["lat"], rec["lon"]])
                return {"ok": True}
            self.device_seq += 1
            rec["id"], d["det_rx"] = self.device_seq, now
            d["detections"].append(rec)
            if image is not None:
                d["images"][rec["id"]] = image
                while len(d["images"]) > IMAGES_KEPT:
                    d["images"].popitem(last=False)
            return {"ok": True, "id": rec["id"]}

    def device_state(self):
        now = time.time()
        with self.device_lock:
            out = []
            for did, d in sorted(self.devices.items(), key=lambda kv: -max(kv[1]["rx"], kv[1]["det_rx"])):
                out.append({"device_id": did, "latest": d["latest"], "age_s": round(now - d["rx"], 1) if d["rx"] else None,
                            "track": list(d["track"]),
                            "detections": [{**x, "has_image": x["id"] in d["images"]} for x in d["detections"]]})
        return {"enabled": bool(self.device_key), "server_time": now, "devices": out}

    def device_image(self, parts):
        if len(parts) != 1 or not parts[0].isdigit():
            raise Fail(404, "Not found.")
        with self.device_lock:
            for d in self.devices.values():
                if int(parts[0]) in d["images"]:
                    return d["images"][int(parts[0])]
        raise Fail(404, "No picture.")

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
        if method == "GET" and parts == ["device", "state"]:
            return self.device_state()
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
            cur = self.run("update detections set status=? where id=? and status='pending'", status, int(parts[1]))
            if cur.rowcount != 1:
                raise Fail(409, "Already reviewed.")
            return {"status": status}
        if method == "GET" and admin and parts == ["fleet"]:
            out = []
            for m in self.rows("select * from missions where status='in_progress'"):
                v = self.mission_view(m, role, full=True)
                out.append({k: v[k] for k in ("id", "owner", "name", "progress", "positions", "expected_return", "paths")})
            return out
        raise Fail(404, "Not found.")

    def image(self, parts, user, role):
        """/image/<mission>/drone/<n>  or  /image/<mission>/detection/<id>. Administrator only."""
        if len(parts) != 3 or not (parts[0].isdigit() and parts[2].isdigit()):
            raise Fail(404, "Not found.")
        if role != "admin":                                 # saved frames show unchecked boxes too
            raise Fail(404, "Not found.")
        m = self.mission(int(parts[0]), user, role)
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
    extra_hosts = set()        # --allow-host names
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

    def host_allowed(self, host):
        """Loopback names always; the bound address; with --host 0.0.0.0 also this computer's LAN addresses."""
        bound = self.server.server_address[0]
        if host in ("127.0.0.1", "localhost") or host in self.extra_hosts:
            return True
        if bound == "127.0.0.1":
            return False
        if bound != "0.0.0.0":
            return host == bound
        return host in lan_addresses() or host in lan_addresses(refresh=True)

    def handle_request(self, method):
        try:
            # only answer to the names this server is meant to be reached by (stops DNS rebinding)
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if not self.host_allowed(host):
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
            if method == "POST" and len(parts) == 3 and parts[:2] == ["api", "device"]:   # devices: key, not session
                reply = self.app.device_post(parts[2], body, self.headers.get("X-Device-Key", ""), self.client_address[0])
                return self.send(200, json.dumps(reply).encode())
            if method == "POST" and path == "/api/login":
                token = self.app.login(str(body.get("user", ""))[:40], str(body.get("password", ""))[:200], self.client_address[0])
                return self.send(200, b"{}", cookie=f"session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_SECONDS}")
            token, user, role = self.session()
            if method == "POST" and path == "/api/logout":
                self.app.sessions.pop(token, None)
                return self.send(200, b"{}", cookie="session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")
            if parts[:1] == ["api"]:
                return self.send(200, json.dumps(self.app.api(method, parts[1:], body, user, role)).encode())
            if method == "GET" and parts[:2] == ["image", "device"]:
                return self.send(200, self.app.device_image(parts[2:]), "image/jpeg")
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
    ap.add_argument("--allow-host", action="append", default=[], help="extra host name the server answers to")
    a = ap.parse_args()
    Handler.app = App(a.config)
    Handler.extra_hosts = set(a.allow_host)
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}   accounts: {DATA / 'accounts.txt'}", flush=True)
    if a.host == "0.0.0.0":
        for ip in sorted(ip for ip in lan_addresses() if not ip.startswith("169.254.")):    # skip link-local adapters
            print(f"LAN: http://{ip}:{a.port}   (devices post here; plain HTTP, private network only)", flush=True)
    print("device input:", "ON (DEVICE_KEY set)" if Handler.app.device_key else "OFF (set DEVICE_KEY to enable)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
