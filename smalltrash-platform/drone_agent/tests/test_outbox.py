"""Offline outbox + sender: ordering, PUBACK-gated `sent`, replay after reconnect, track batches."""
import base64
import gzip
import json

import pytest

from agent.outbox import Outbox
from agent.sender import MAX_INFLIGHT, Sender

DET_TOPIC, TEL_TOPIC, TRACK_TOPIC = "drones/d1/detections", "drones/d1/telemetry", "drones/d1/track"


class FakeLink:
    """Mimics MqttLink: publish() returns a mid while connected; PUBACKs are delivered by the test."""

    def __init__(self):
        self.connected = False
        self.network_up = True
        self.published = []      # (mid, topic, payload(dict), qos)
        self.acked = set()
        self._mid = 0

    def publish(self, topic, payload, qos=1, retain=False):
        if not self.connected:
            return None
        self._mid += 1
        data = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
        self.published.append((self._mid, topic, data, qos))
        return self._mid

    def unacked(self):
        return [p for p in self.published if p[3] == 1 and p[0] not in self.acked]


class FakeUploader:
    def __init__(self):
        self.uploaded = []
        self.fail = False

    def upload(self, path, key):
        if self.fail:
            raise ConnectionError("network down")
        self.uploaded.append(key)


@pytest.fixture()
def env(tmp_path):
    ob = Outbox(str(tmp_path / "agent.db"))
    link = FakeLink()
    up = FakeUploader()
    sender = Sender(ob, link, up, TRACK_TOPIC)
    return ob, link, up, sender


def ack(link, sender, n=None):
    for mid, *_ in link.unacked()[:n]:
        link.acked.add(mid)
        sender.on_puback(mid)


def add_dets(ob, n, offline, image=False, tmp=None):
    out = []
    for i in range(n):
        path = None
        if image:
            path = str(tmp / "img{}.jpg".format(len(out)))
            open(path, "wb").write(b"jpeg")
        out.append(ob.add_detection(DET_TOPIC, {"class": "Plastic", "confidence": 0.9, "lat": 35.5, "lon": 11.06},
                                    offline=offline, mission_id="m1", image_path=path,
                                    image_key="d1/m1/{}.jpg".format(i) if image else None))
    return out


def det_seqs(link, start=0):
    return [p[2]["seq"] for p in link.published[start:] if p[1] == DET_TOPIC]


def test_detections_go_out_in_order_and_are_sent_only_after_puback(env):
    ob, link, up, sender = env
    dets = add_dets(ob, 25, offline=True)
    assert [d["seq"] for d in dets] == list(range(1, 26))
    assert all(d["late"] for d in dets)          # created while offline -> late=true

    sender.flush_once()                          # link down: nothing leaves, nothing is marked
    assert link.published == [] and ob.stats()["detection"]["sent"] == 0

    link.connected = True
    sender.flush_once()
    assert det_seqs(link) == list(range(1, MAX_INFLIGHT + 1))   # bounded in-flight window, in order
    assert ob.stats()["detection"]["sent"] == 0                 # no PUBACK yet -> still unsent

    while ob.stats()["detection"]["sent"] < 25:
        ack(link, sender)
        sender.flush_once()
    assert det_seqs(link) == list(range(1, 26))                 # each published exactly once, in order
    assert ob.pending_detections() == []


def test_replay_after_reconnect_preserves_order_and_loses_nothing(env):
    ob, link, up, sender = env
    online = add_dets(ob, 10, offline=False)
    link.connected = True
    sender.flush_once()
    ack(link, sender, n=4)                       # 4 PUBACKs arrive, then the link dies
    link.connected = False
    sender.on_disconnected()
    offline = add_dets(ob, 5, offline=True)      # recorded during the outage
    assert not any(d["late"] for d in online) and all(d["late"] for d in offline)
    assert ob.stats()["detection"] == {"n": 15, "sent": 4, "offline": 5}

    mark = len(link.published)
    link.connected = True                        # reconnect
    sender.on_connected(first=False)
    while ob.pending_detections():
        sender.flush_once()
        ack(link, sender)
    replayed = det_seqs(link, mark)
    assert replayed == list(range(5, 16))        # unacked 5..10 re-sent first, then the offline ones
    all_ids = {p[2]["id"] for p in link.published}
    assert all_ids == {d["id"] for d in online + offline}       # nothing lost
    # at-least-once: duplicates are allowed only for messages that were in flight (5..10)
    dup_seqs = sorted(s for s in set(det_seqs(link)) if det_seqs(link).count(s) > 1)
    assert dup_seqs == list(range(5, 11))


def test_offline_telemetry_is_sent_as_one_gzip_track_batch(env):
    ob, link, up, sender = env
    for i in range(40):
        ob.add_telemetry(TEL_TOPIC, {"ts": 1000 + i * 0.5, "lat": 35.5 + i * 1e-5, "lon": 11.06, "mode": "AUTO"},
                         offline=True, mission_id="m1")
    link.connected = True
    sender.flush_once()
    tracks = [p for p in link.published if p[1] == TRACK_TOPIC]
    assert len(tracks) == 1 and tracks[0][3] == 1                # one QoS1 message
    msg = tracks[0][2]
    points = json.loads(gzip.decompress(base64.b64decode(msg["data"])))
    assert msg["encoding"] == "gzip+base64" and msg["count"] == 40 and msg["mission_id"] == "m1"
    assert [p["ts"] for p in points] == [1000 + i * 0.5 for i in range(40)]
    assert ob.stats()["telemetry"]["sent"] == 0                 # waits for the PUBACK
    sender.flush_once()
    assert len([p for p in link.published if p[1] == TRACK_TOPIC]) == 1   # not re-sent while in flight
    ack(link, sender)
    assert ob.stats()["telemetry"]["sent"] == 40

    ob.add_telemetry(TEL_TOPIC, {"ts": 2000, "lat": 35.5, "lon": 11.06, "mode": "AUTO"}, offline=False,
                     mission_id="m1")
    sender.flush_once()
    live = [p for p in link.published if p[1] == TEL_TOPIC]
    assert len(live) == 1 and live[0][3] == 0                   # live telemetry: QoS0
    assert ob.stats()["telemetry"]["sent"] == 41


def test_image_is_uploaded_before_its_detection_and_failures_keep_order(env, tmp_path):
    ob, link, up, sender = env
    add_dets(ob, 3, offline=True, image=True, tmp=tmp_path)
    link.connected = True
    up.fail = True
    sender.flush_once()
    assert det_seqs(link) == []                                 # no detection before its image
    up.fail = False
    sender._image_retry_at.clear()
    while ob.pending_detections():
        sender.flush_once()
        ack(link, sender)
    assert up.uploaded == ["d1/m1/0.jpg", "d1/m1/1.jpg", "d1/m1/2.jpg"]
    assert det_seqs(link) == [1, 2, 3]


def test_outbox_survives_restart_and_seq_never_repeats(tmp_path):
    path = str(tmp_path / "agent.db")
    ob = Outbox(path)
    add_dets(ob, 3, offline=True)
    ob.close()
    ob2 = Outbox(path)
    assert [json.loads(r.payload)["seq"] for r in ob2.pending_detections()] == [1, 2, 3]
    assert add_dets(ob2, 1, offline=False)[0]["seq"] == 4
