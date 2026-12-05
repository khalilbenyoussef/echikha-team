"""Backend MQTT client (paho-mqtt v2 API).

Subscribes to every drone's uplink topics and hands them to the Ingestor. It uses a persistent session
(clean_session=False, fixed client id), so the broker queues QoS1 detections while the backend is down.
"""
from __future__ import annotations

import json
import logging
import ssl
import threading

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from .config import Settings
from .ingest import Ingestor

log = logging.getLogger(__name__)

UPLINK = ("telemetry", "detections", "status", "ack", "track")
CONTROL_RESPONSE = "$CONTROL/dynamic-security/v1/response"


class BrokerUnavailable(RuntimeError):
    pass


class MqttService:
    def __init__(self, settings: Settings, ingestor: Ingestor, emit):
        self.s = settings
        self.ingestor = ingestor
        self.emit = emit
        self.connected = False
        self.on_control = None          # dynamic-security responses (set by app.state)
        self._lock = threading.Lock()
        c = mqtt.Client(CallbackAPIVersion.VERSION2, client_id=settings.mqtt_client_id,
                        clean_session=False, protocol=mqtt.MQTTv311)
        c.username_pw_set(settings.mqtt_username, settings.mqtt_password)
        if settings.mqtt_tls:
            c.tls_set(ca_certs=settings.mqtt_ca_cert or None, cert_reqs=ssl.CERT_REQUIRED)
        c.reconnect_delay_set(min_delay=1, max_delay=15)
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.on_message = self._on_message
        self.client = c

    def start(self) -> None:
        self.client.connect_async(self.s.mqtt_host, self.s.mqtt_port, keepalive=30)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()

    # -------------------------------------------------------------- callbacks
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("MQTT connect refused: %s", reason_code)
            return
        self.connected = True
        log.info("MQTT connected to %s:%s (session present=%s)", self.s.mqtt_host, self.s.mqtt_port,
                 flags.session_present)
        client.subscribe([(f"drones/+/{t}", 1) for t in UPLINK] + [(CONTROL_RESPONSE, 1)])
        self.emit({"type": "broker", "data": {"connected": True}})

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        log.warning("MQTT disconnected: %s", reason_code)
        self.emit({"type": "broker", "data": {"connected": False}})

    def _on_message(self, client, userdata, msg: mqtt.MQTTMessage):
        if msg.topic == CONTROL_RESPONSE:
            if self.on_control is not None:
                self.on_control(msg.payload)
            return
        parts = msg.topic.split("/")
        if len(parts) != 3 or parts[0] != "drones":
            return
        try:
            self.ingestor.handle(parts[1], parts[2], msg.payload)
        except Exception:  # noqa: BLE001 - never kill the network thread
            log.exception("failed to ingest %s", msg.topic)

    # -------------------------------------------------------------- downlink
    def publish_json(self, topic: str, payload: dict | None, qos: int = 1, retain: bool = False) -> None:
        if not self.connected:
            raise BrokerUnavailable("MQTT broker unreachable")
        data = b"" if payload is None else json.dumps(payload, separators=(",", ":"))
        info = self.client.publish(topic, data, qos=qos, retain=retain)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise BrokerUnavailable(f"publish failed: {mqtt.error_string(info.rc)}")

    def send_mission(self, drone_id: str, payload: dict) -> None:
        self.publish_json(f"drones/{drone_id}/mission", payload, qos=1, retain=True)

    def clear_mission(self, drone_id: str) -> None:
        self.publish_json(f"drones/{drone_id}/mission", None, qos=1, retain=True)

    def send_cmd(self, drone_id: str, payload: dict) -> None:
        self.publish_json(f"drones/{drone_id}/cmd", payload, qos=1)
