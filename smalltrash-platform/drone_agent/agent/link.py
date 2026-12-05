"""MQTT data link (paho-mqtt v2 API) with reconnect/backoff, Last Will and a demo kill switch.

* clean_session=False + fixed client id (= drone id): the broker keeps our subscriptions and queues QoS1
  commands while we are offline.
* keepalive 15 s: the broker detects a dead link within ~22 s (1.5 x keepalive) and publishes the
  Last Will {"state": "offline"} (retained) on drones/{id}/status.
* We run paho's network loop ourselves (client.loop()) so that we control reconnection:
  exponential backoff 1 -> 30 s with jitter, and no reconnection at all during a simulated outage.
  Every call on the paho client goes through one re-entrant lock: paho writes to the socket from the
  calling thread, so concurrent publishers could otherwise interleave packet bytes.
* kill(seconds): closes the TCP socket WITHOUT an MQTT DISCONNECT, exactly like a lost 4G link, so the
  broker fires the Last Will, then refuses to reconnect (and blocks HTTP uploads) for `seconds`.
"""
from __future__ import annotations

import json
import logging
import random
import socket
import ssl
import threading
import time
from typing import Callable, Optional

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from .config import Config

log = logging.getLogger("agent.link")


class MqttLink:
    def __init__(self, cfg: Config,
                 on_message: Callable[[str, bytes], None],
                 on_connected: Optional[Callable[[bool], None]] = None,
                 on_puback: Optional[Callable[[int], None]] = None,
                 on_disconnected: Optional[Callable[[], None]] = None):
        self.cfg = cfg
        self._on_message_cb = on_message
        self._on_connected_cb = on_connected
        self._on_puback_cb = on_puback
        self._on_disconnected_cb = on_disconnected
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._kill_until = 0.0
        self._ever_connected = False
        self._lost_since: Optional[float] = time.time()
        self._will_payload = json.dumps({"state": "offline", "mission_id": None})
        self._thread: Optional[threading.Thread] = None
        self._io = threading.RLock()

        c = mqtt.Client(CallbackAPIVersion.VERSION2, client_id=cfg.drone_id, clean_session=False,
                        protocol=mqtt.MQTTv311)
        c.username_pw_set(cfg.mqtt_username, cfg.mqtt_password)
        if cfg.mqtt_tls:
            c.tls_set(ca_certs=cfg.mqtt_ca_cert or None, cert_reqs=ssl.CERT_REQUIRED)
        c.max_inflight_messages_set(20)
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.on_message = self._on_message
        c.on_publish = self._on_publish
        self.client = c

    # ------------------------------------------------------------------ public API
    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def network_up(self) -> bool:
        """False during a simulated outage (also blocks HTTP uploads)."""
        return time.time() >= self._kill_until

    @property
    def offline_for(self) -> float:
        return 0.0 if self._lost_since is None else time.time() - self._lost_since

    def set_last_will(self, mission_id: Optional[str]) -> None:
        """Takes effect at the next (re)connection."""
        self._will_payload = json.dumps({"state": "offline", "mission_id": mission_id})

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="mqtt-link", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            with self._io:
                self.client.disconnect()
        except Exception:  # noqa: BLE001
            pass
        if self._thread:
            self._thread.join(timeout=5)

    def publish(self, topic: str, payload, qos: int = 1, retain: bool = False) -> Optional[int]:
        """Returns the message id, or None if the link is down (caller keeps the message)."""
        if not self.connected:
            return None
        data = payload if isinstance(payload, (bytes, str)) else json.dumps(payload, separators=(",", ":"))
        with self._io:
            info = self.client.publish(topic, data, qos=qos, retain=retain)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            return None
        return info.mid

    def kill(self, seconds: float) -> None:
        """Simulated link loss: hard-drop the TCP connection (-> Last Will) and stay offline for `seconds`."""
        self._kill_until = time.time() + seconds
        log.warning("SIMULATED NETWORK LOSS for %.0f s: dropping the link without DISCONNECT", seconds)
        sock = self.client.socket()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    # ------------------------------------------------------------------ network loop
    def _run(self) -> None:
        backoff = 1.0
        next_try = 0.0
        while not self._stop.is_set():
            if not self.connected:
                now = time.time()
                if now < self._kill_until or now < next_try:
                    time.sleep(0.2)
                    continue
                try:
                    with self._io:
                        self.client.will_set(self.cfg.topic("status"), self._will_payload, qos=1, retain=True)
                        if self._ever_connected:
                            self.client.reconnect()
                        else:
                            self.client.connect(self.cfg.mqtt_host, self.cfg.mqtt_port,
                                                keepalive=self.cfg.mqtt_keepalive)
                    # wait for CONNACK
                    deadline = time.time() + 10
                    while not self.connected and time.time() < deadline and not self._stop.is_set():
                        with self._io:
                            rc = self.client.loop(timeout=0.1)
                        if rc != mqtt.MQTT_ERR_SUCCESS:
                            break
                    if not self.connected:
                        raise ConnectionError("no CONNACK")
                    backoff = 1.0
                except Exception as exc:  # noqa: BLE001
                    delay = min(backoff, 30.0) * (0.75 + random.random() * 0.5)
                    log.info("MQTT connect to %s:%s failed (%s), retry in %.1f s",
                             self.cfg.mqtt_host, self.cfg.mqtt_port, exc, delay)
                    next_try = time.time() + delay
                    backoff = min(backoff * 2.0, 30.0)
                    self._safe_close()
                    continue
            with self._io:
                rc = self.client.loop(timeout=0.05)
            if rc != mqtt.MQTT_ERR_SUCCESS and self.connected:
                self._mark_lost("loop rc={}".format(mqtt.error_string(rc)))
            time.sleep(0.002)  # let publishers grab the lock

    def _safe_close(self) -> None:
        with self._io:
            sock = self.client.socket()
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def _mark_lost(self, why: str) -> None:
        if self._connected.is_set():
            self._connected.clear()
            self._lost_since = time.time()
            log.warning("MQTT link lost (%s): mission continues, data buffered in the outbox", why)
            if self._on_disconnected_cb:
                self._on_disconnected_cb()

    # ------------------------------------------------------------------ paho callbacks (network thread)
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("MQTT connection refused: %s", reason_code)
            return
        first = not self._ever_connected
        self._ever_connected = True
        was_offline = self.offline_for
        self._lost_since = None
        client.subscribe([(self.cfg.topic("mission"), 1), (self.cfg.topic("cmd"), 1)])
        self._connected.set()
        log.info("MQTT connected to %s:%s (session present=%s, offline for %.1f s)",
                 self.cfg.mqtt_host, self.cfg.mqtt_port, flags.session_present, was_offline)
        if self._on_connected_cb:
            self._on_connected_cb(first)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self._mark_lost(str(reason_code))

    def _on_message(self, client, userdata, msg):
        self._on_message_cb(msg.topic, msg.payload)

    def _on_publish(self, client, userdata, mid, reason_code, properties):
        if self._on_puback_cb:
            self._on_puback_cb(mid)
