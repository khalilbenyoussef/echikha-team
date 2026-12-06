"""End to end: starts the server on a throwaway data folder and acts as buyer and administrator.
   python test_server.py      (needs numpy, opencv, onnxruntime and the model named in config.json)
"""
import json, os, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEA = [[36.8900, 10.3700], [36.8900, 10.3711], [36.8909, 10.3711], [36.8909, 10.3700]]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base):
        self.base, self.cookie = base, ""

    def call(self, path, body=None, headers=None):
        h = {"Cookie": self.cookie, "Content-Type": "application/json", "X-App": "1", **(headers or {})}
        req = urllib.request.Request(self.base + path, None if body is None else json.dumps(body).encode(), h)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.headers.get("Set-Cookie"):
                    self.cookie = r.headers["Set-Cookie"].split(";")[0]
                data = r.read()
                return r.status, (json.loads(data) if "json" in r.headers["Content-Type"] else data)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())


def expect(got, status, what):
    assert got[0] == status, f"{what}: expected {status}, got {got}"
    print("ok", what)
    return got[1]


def main():
    tmp = Path(tempfile.mkdtemp())
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    cfg.update(detect_conf=0.001, sim_steps=4, sim_step_seconds=0.1)      # low threshold so detections exist to test with
    (tmp / "config.json").write_text(json.dumps(cfg))
    port = free_port()
    server = subprocess.Popen([sys.executable, str(HERE / "server.py"), "--port", str(port), "--config", str(tmp / "config.json")],
                              env={**os.environ, "MISSION_DATA": str(tmp / "data")})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        passwords = dict(l.split() for l in (tmp / "data" / "accounts.txt").read_text().splitlines()[2:])
        anon, buyer, admin = Client(base), Client(base), Client(base)
        expect(anon.call("/api/missions"), 401, "no session is refused")
        expect(anon.call("/api/login", {"user": "admin", "password": "wrong"}), 401, "wrong password is refused")
        expect(anon.call("/api/login", {"user": "admin", "password": passwords["admin"]}, {"X-App": "0"}), 403, "post without the app header is refused")
        expect(anon.call("/api/missions", headers={"Host": "evil.example"}), 403, "unknown host name is refused")
        expect(anon.call("/data/accounts.txt"), 401, "account file is not served")
        expect(anon.call("/../server.py"), 401, "source files are not served")
        expect(buyer.call("/api/login", {"user": "buyer", "password": passwords["buyer"]}), 200, "buyer signs in")
        expect(admin.call("/api/login", {"user": "admin", "password": passwords["admin"]}), 200, "admin signs in")

        q = expect(buyer.call("/api/quote", {"polygon": SEA, "drones": 2}), 200, "buyer gets a quote")
        print("   depth", q["depth_m"], "m,", q["depth_source"], "price", q["price"])
        assert "profit" not in q and "running_cost" not in q, "buyer must not see the margin"
        expect(buyer.call("/api/quote", {"polygon": SEA, "drones": 99}), 400, "too many drones is refused")
        mid = expect(buyer.call("/api/missions", {"polygon": SEA, "drones": 2, "name": "<img src=x>", "price": 1}), 200, "buyer requests")["id"]
        mine = expect(buyer.call(f"/api/missions/{mid}"), 200, "buyer sees own mission")
        assert mine["quote"]["price"] == q["price"] and "profit" not in mine["quote"]
        expect(buyer.call(f"/api/missions/{mid}/decision", {"approve": True}), 404, "buyer cannot approve")
        expect(buyer.call(f"/api/missions/{mid}/dispatch", {}), 404, "buyer cannot dispatch")
        expect(buyer.call("/api/fleet"), 404, "buyer cannot see the fleet")
        expect(admin.call(f"/api/missions/{mid}/dispatch", {}), 409, "no dispatch before approval")
        expect(admin.call(f"/api/missions/{mid}/decision", {"approve": True}), 200, "admin approves")
        expect(admin.call(f"/api/missions/{mid}/dispatch", {}), 200, "admin dispatches")
        expect(admin.call(f"/api/missions/{mid}/dispatch", {}), 409, "second dispatch is refused")
        for _ in range(300):
            m = admin.call(f"/api/missions/{mid}")[1]
            if m["status"] != "in_progress":
                break
            time.sleep(0.2)
        assert m["status"] == "completed", m["status"]
        assert m["evaluation"]["frames"] == 8 and m["evaluation"]["found"] <= m["evaluation"]["objects"], m["evaluation"]
        print("ok mission evaluation", m["evaluation"])
        assert "evaluation" not in buyer.call(f"/api/missions/{mid}")[1]
        assert m["quote"]["profit"] > 0 and m["expected_return"] > m["dispatched"]
        print("ok mission completed with", len(m["detections"]), "detections")
        jpg = expect(admin.call(f"/image/{mid}/drone/0"), 200, "admin sees the drone camera")
        assert jpg[:2] == b"\xff\xd8"
        pending = [d for d in m["detections"] if d["status"] == "pending"]
        assert pending, "expected doubtful detections at this low threshold"
        theirs = buyer.call(f"/api/missions/{mid}")[1]
        assert all(d["status"] in ("auto", "confirmed") for d in theirs["detections"])
        d = pending[0]["id"]
        expect(buyer.call(f"/image/{mid}/detection/{d}"), 404, "buyer cannot see an unchecked picture")
        expect(buyer.call(f"/api/detections/{d}/review", {"keep": True}), 404, "buyer cannot review")
        expect(admin.call(f"/image/{mid}/detection/{d}"), 200, "admin sees the doubtful picture")
        expect(admin.call(f"/api/detections/{d}/review", {"keep": True}), 200, "admin confirms it")
        expect(buyer.call(f"/image/{mid}/detection/{d}"), 404, "buyer never gets raw frames")
        expect(buyer.call(f"/image/{mid}/drone/0"), 404, "buyer never gets the live camera")
        expect(buyer.call("/api/learning"), 404, "buyer cannot see the learning queue")
        s = expect(admin.call("/api/learning"), 200, "admin sees the learning queue")
        f = s["frame"]
        expect(admin.call(f"/api/frames/{f['id']}/verdict", {"complete": True}), 409, "a frame with unjudged boxes cannot be completed")
        assert admin.call(f"/image/{f['mission']}/frame/{f['id']}")[1][:2] == b"\xff\xd8"
        expect(buyer.call(f"/image/{f['mission']}/frame/{f['id']}"), 404, "buyer cannot see frames to check")
        for box in f["boxes"]:
            if box["status"] in ("pending", "auto"):
                assert admin.call(f"/api/detections/{box['id']}/review", {"keep": box["conf"] > 0.01})[0] == 200
        expect(admin.call(f"/api/frames/{f['id']}/verdict", {"complete": True}), 200, "frame completed after judging every box")
        r = expect(admin.call("/api/learning/export", {}), 200, "export request")
        assert r["exported"] == 0 and r["checked_frames"] >= 1 and "test images" in r["reason"], r
        print("ok test frames are protected from training")
        other = expect(admin.call("/api/missions", {"polygon": SEA, "drones": 1, "name": "internal"}), 200, "admin-owned mission")["id"]
        expect(buyer.call(f"/api/missions/{other}"), 404, "buyer cannot read someone else's mission")
        expect(buyer.call("/api/logout", {}), 200, "logout")
        expect(buyer.call("/api/missions"), 401, "session ends at logout")
        for _ in range(5):
            anon.call("/api/login", {"user": "admin", "password": "x"})
        expect(anon.call("/api/login", {"user": "admin", "password": "x"}), 429, "repeated guessing is slowed down")
        print("ALL PASSED")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
