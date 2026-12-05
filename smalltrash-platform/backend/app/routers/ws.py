from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from ..access import drone_scope, principal_from_token
from ..db import SessionLocal
from ..models import Drone
from ..serializers import drone_list
from ..state import mqtt_service
from ..ws_hub import hub

router = APIRouter()
AUTH_TIMEOUT_S = 5


def _auth(token: str):
    with SessionLocal() as s:
        return principal_from_token(s, token)


def _snapshot(principal) -> dict:
    with SessionLocal() as s:
        drones = list(s.scalars(select(Drone).where(drone_scope(principal)).order_by(Drone.id)))
        out = drone_list(s, drones, principal.is_admin)
    return {"type": "snapshot", "data": {"drones": out, "broker_connected": mqtt_service.connected,
                                         "user": {"id": str(principal.id), "role": principal.role}}}


@router.websocket("/ws")
async def websocket(ws: WebSocket):
    """Live events, filtered per user (ws_hub.py). The first message must be {"type":"auth","token":"<access>"}
    (not a query parameter, so the token never lands in proxy logs)."""
    await ws.accept()
    try:
        first = json.loads(await asyncio.wait_for(ws.receive_text(), AUTH_TIMEOUT_S))
        principal = await asyncio.to_thread(_auth, str(first.get("token", ""))) if first.get("type") == "auth" else None
    except (asyncio.TimeoutError, ValueError, AttributeError, WebSocketDisconnect):
        principal = None
    if principal is None:
        await ws.close(code=4401)
        return
    hub.add(ws, principal)
    try:
        await ws.send_json(await asyncio.to_thread(_snapshot, principal))
        while True:  # keep the socket open; clients may send pings
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        pass
    finally:
        hub.disconnect(ws)
