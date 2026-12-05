"""Drone MQTT accounts in Mosquitto's dynamic-security plugin, driven live by the backend (no broker restart).

The backend itself is a static account (password file + ACL file, see broker/acl) allowed to publish on
$CONTROL/dynamic-security/v1. Every fleet drone gets:
  * a role `drone-<id>` that may only publish its uplink topics drones/<id>/{telemetry,detections,status,ack,track}
    and only subscribe to its downlink topics drones/<id>/{mission,cmd} (everything else: plugin default = deny)
  * a client (username = drone id) with that role and a random password, shown once to the admin.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid

from .mqtt_service import BrokerUnavailable

log = logging.getLogger(__name__)

TOPIC = "$CONTROL/dynamic-security/v1"
RESPONSE_TOPIC = TOPIC + "/response"
UPLINK = ("telemetry", "detections", "status", "ack", "track")
DOWNLINK = ("mission", "cmd")


class DynSecError(RuntimeError):
    pass


def role_name(drone_id: str) -> str:
    return f"drone-{drone_id}"


def drone_acl(drone_id: str) -> list[dict]:
    acl = [{"acltype": "publishClientSend", "topic": f"drones/{drone_id}/{t}", "allow": True} for t in UPLINK]
    acl += [{"acltype": "subscribePattern", "topic": f"drones/{drone_id}/{t}", "allow": True} for t in DOWNLINK]
    return acl


class DynSec:
    def __init__(self, mqtt_service, timeout_s: float = 5.0):
        self.mqtt = mqtt_service
        self.timeout_s = timeout_s
        self._pending: dict[str, dict] = {}
        self._lock = threading.Lock()

    # -------------------------------------------------------------- transport
    def on_response(self, raw: bytes) -> None:
        try:
            responses = json.loads(raw).get("responses", [])
        except (ValueError, AttributeError):
            return
        with self._lock:
            for r in responses:
                waiter = self._pending.get(str(r.get("correlationData")))
                if waiter is not None:
                    waiter["responses"][str(r.get("correlationData"))] = r
                    if len(waiter["responses"]) == waiter["n"]:
                        waiter["event"].set()

    def execute(self, commands: list[dict], tolerate: tuple[str, ...] = ()) -> list[dict]:
        """Send commands, wait for every response. Errors containing a `tolerate` substring are not raised."""
        ids = []
        cmds = []
        for c in commands:
            cid = uuid.uuid4().hex
            ids.append(cid)
            cmds.append({**c, "correlationData": cid})
        waiter = {"n": len(ids), "responses": {}, "event": threading.Event()}
        with self._lock:
            for cid in ids:
                self._pending[cid] = waiter
        try:
            self.mqtt.publish_json(TOPIC, {"commands": cmds}, qos=1)
            if not waiter["event"].wait(self.timeout_s):
                raise BrokerUnavailable("the broker did not answer the dynamic-security command "
                                        "(is mosquitto_dynamic_security.so loaded? see broker/mosquitto.conf)")
        finally:
            with self._lock:
                for cid in ids:
                    self._pending.pop(cid, None)
        out = [waiter["responses"][cid] for cid in ids]
        for c, r in zip(cmds, out):
            err = r.get("error")
            if err and not any(t in err for t in tolerate):
                raise DynSecError(f"{c['command']}: {err}")
        return out

    # -------------------------------------------------------------- drone accounts
    def ensure_drone(self, drone_id: str, password: str, textname: str = "") -> None:
        """Create (or repair) the drone's role, ACL and client, and set its password. Idempotent."""
        role = role_name(drone_id)
        cmds = [{"command": "createRole", "rolename": role, "textname": f"drone {drone_id}"}]
        cmds += [{"command": "addRoleACL", "rolename": role, **a} for a in drone_acl(drone_id)]
        self.execute(cmds, tolerate=("already exists",))
        res = self.execute([{"command": "createClient", "username": drone_id, "password": password,
                             "textname": textname or drone_id, "roles": [{"rolename": role}]}],
                           tolerate=("already exists",))
        if res[0].get("error"):     # client existed (an earlier attempt): bring it in line
            self.execute([{"command": "setClientPassword", "username": drone_id, "password": password},
                          {"command": "addClientRole", "username": drone_id, "rolename": role},
                          {"command": "enableClient", "username": drone_id}],
                         tolerate=("already",))
        log.info("broker account ready for drone %s", drone_id)

    def set_password(self, drone_id: str, password: str) -> None:
        # disable + enable disconnects a session still using the old password
        self.execute([{"command": "setClientPassword", "username": drone_id, "password": password},
                      {"command": "disableClient", "username": drone_id},
                      {"command": "enableClient", "username": drone_id}])

    def set_enabled(self, drone_id: str, enabled: bool) -> None:
        self.execute([{"command": "enableClient" if enabled else "disableClient", "username": drone_id}])

    def has_client(self, drone_id: str) -> bool:
        r = self.execute([{"command": "getClient", "username": drone_id}], tolerate=("not found",))
        return not r[0].get("error")
