"""Scheduled missions: overlap check at booking time and the firing loop.

The schedule lives in the database (missions.status = 'scheduled', scheduled_at), so it survives restarts and
several backend instances can run the loop: due rows are claimed with SELECT ... FOR UPDATE SKIP LOCKED.

At the scheduled time the drone must be online, enabled, still owned by the mission owner, not busy with another
mission, and the mission must be feasible on its current battery. Then the mission is published (retained, QoS 1)
with autostart: the start command follows the drone's ack (ingest.on_ack). Otherwise the occurrence is 'missed'
with the reason, and the owner gets a notification. A repeating mission books its next occurrence either way.
"""
from __future__ import annotations

import asyncio
import bisect
import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .ingest import ACTIVE
from .models import Drone, DroneModel, Mission, Notification, User

log = logging.getLogger("scheduler")

MARGIN_S = 600            # gap kept between two missions of one drone (on top of the estimated duration)
LATE_GRACE_S = 600        # fired later than this (platform down) -> missed
HORIZON = timedelta(days=366)
STEP = {"daily": timedelta(days=1), "weekly": timedelta(weeks=1)}


def occurrences(start: datetime, repeat: str, until: datetime | None, limit: datetime | None = None) -> list[datetime]:
    if repeat not in STEP:
        return [start]
    end = min(x for x in (until, start + HORIZON, limit) if x is not None)
    out, t = [], start
    while t <= end and len(out) < 400:
        out.append(t)
        t += STEP[repeat]
    return out or [start]


def window_s(m: Mission) -> float:
    return float(m.est_time_s or 0) + MARGIN_S


def find_overlap(db: Session, drone_id: str, start: datetime, repeat: str, until: datetime | None,
                 duration_s: float, exclude: object = None) -> tuple[Mission, datetime] | None:
    """First scheduled mission of the drone whose (repeated) slots overlap the new ones, with the clash time."""
    mine = occurrences(start, repeat, until)
    first, last = mine[0], mine[-1] + timedelta(seconds=duration_s + MARGIN_S)
    for other in db.scalars(select(Mission).where(Mission.drone_id == drone_id, Mission.status == "scheduled",
                                                  Mission.id != exclude)):
        w = window_s(other)
        slots = [t for t in occurrences(other.scheduled_at, other.repeat, other.repeat_until, last)
                 if t + timedelta(seconds=w) > first]
        for a in mine:
            a_end = a + timedelta(seconds=duration_s + MARGIN_S)
            i = bisect.bisect_left(slots, a - timedelta(seconds=w))
            for b in slots[i:]:
                if b >= a_end:
                    break
                if b + timedelta(seconds=w) > a:
                    return other, b
    return None


def notify(db: Session, user_id, kind: str, title: str, body: str = "", mission_id=None) -> dict | None:
    if user_id is None:
        return None
    n = Notification(user_id=user_id, kind=kind, title=title[:200], body=body[:500], mission_id=mission_id,
                     created_at=datetime.now(timezone.utc))
    db.add(n)
    db.flush()
    return {"type": "notification", "user_id": str(user_id), "data": notification_dict(n)}


def notification_dict(n: Notification) -> dict:
    return {"id": n.id, "kind": n.kind, "title": n.title, "body": n.body,
            "mission_id": str(n.mission_id) if n.mission_id else None,
            "created_at": n.created_at.isoformat() if n.created_at else None,
            "read": n.read_at is not None}


def _next_occurrence(db: Session, m: Mission, now: datetime) -> Mission | None:
    step = STEP.get(m.repeat)
    if step is None or m.scheduled_at is None:
        return None
    t = m.scheduled_at + step
    while t <= now:
        t += step
    if m.repeat_until is not None and t > m.repeat_until:
        return None
    copy = Mission(**{c: getattr(m, c) for c in (
        "name", "drone_id", "owner_id", "polygon", "path", "waypoints", "altitude_m", "speed_ms", "overlap",
        "hfov_deg", "line_spacing_m", "footprint_m", "n_lines", "distance_m", "est_time_s", "est_battery_pct",
        "area_m2", "repeat", "repeat_until")}, status="scheduled", scheduled_at=t)
    db.add(copy)
    return copy


def _why_not(db: Session, m: Mission, drone: Drone | None, now: datetime) -> str | None:
    from .routers.missions import feasibility_of      # (late import: the router imports this module's callers)

    if (now - m.scheduled_at).total_seconds() > LATE_GRACE_S:
        return "the platform was not running at the scheduled time"
    if drone is None:
        return f"drone {m.drone_id} no longer exists"
    if not drone.enabled:
        return f"drone {drone.id} is disabled"
    if drone.owner_id != m.owner_id:
        owner = db.get(User, m.owner_id) if m.owner_id else None
        if owner is None or owner.role != "admin":
            return f"drone {drone.id} is no longer in your fleet"
    if not drone.online:
        return f"drone {drone.id} was offline"
    busy = db.get(Mission, drone.mission_id) if drone.mission_id and drone.mission_id != m.id else None
    if busy is not None and busy.status in ACTIVE:
        return f"drone {drone.id} was busy with mission '{busy.name}' ({busy.status})"
    dm = db.get(DroneModel, drone.model_id) if drone.model_id else None
    if dm is not None:
        f = feasibility_of(drone, dm, m.waypoints, m.speed_ms, m.area_m2, m.altitude_m, "current")
        if not f["feasible"]:
            return (f"not enough battery: {f['needed_wh']:.0f} Wh needed, {f['available_wh']:.0f} Wh available "
                    f"(start {f['start_soc_pct']:.0f}%, {f['soc_source']}): swap the pack")
    return None


def fire(db: Session, m: Mission, now: datetime, send_mission) -> list[dict]:
    """Launch or miss one due occurrence. Returns the WebSocket events to emit after the commit."""
    from .routers.missions import mission_payload

    drone = db.get(Drone, m.drone_id, with_for_update=True) if m.drone_id else None
    reason = _why_not(db, m, drone, now)
    events: list[dict] = []
    when = m.scheduled_at.strftime("%Y-%m-%d %H:%M UTC")
    if reason is None:
        dm = db.get(DroneModel, drone.model_id) if drone.model_id else None
        try:
            send_mission(drone.id, mission_payload(m, dm))
        except Exception as exc:  # noqa: BLE001  (broker down)
            reason = f"the MQTT broker was unavailable ({exc})"
    if reason is None:
        m.status, m.sent_at, m.autostart, m.status_reason = "sent", now, True, None
        drone.mission_id = m.id
        log.info("scheduled mission %s sent to %s", m.id, drone.id)
        ev = notify(db, m.owner_id, "started", f"'{m.name}' sent to {drone.id}",
                    f"Scheduled for {when}: it starts as soon as the drone confirms.", m.id)
    else:
        m.status, m.status_reason = "missed", reason[:300]
        log.info("scheduled mission %s missed: %s", m.id, reason)
        ev = notify(db, m.owner_id, "missed", f"'{m.name}' missed", f"Scheduled for {when}: {reason}.", m.id)
    events += [e for e in (ev,) if e]
    events.append({"type": "mission", "data": {"id": str(m.id), "status": m.status, "drone_id": m.drone_id,
                                               "status_reason": m.status_reason}})
    nxt = _next_occurrence(db, m, now)
    if nxt is not None:
        db.flush()
        events.append({"type": "mission", "data": {"id": str(nxt.id), "status": nxt.status, "drone_id": nxt.drone_id}})
    return events


def tick(sf: sessionmaker, send_mission, emit, now: datetime | None = None, batch: int = 20) -> int:
    """Fire every due occurrence (claimed with FOR UPDATE SKIP LOCKED). Returns how many were handled."""
    now = now or datetime.now(timezone.utc)
    events: list[dict] = []
    with sf() as s, s.begin():
        due = s.scalars(select(Mission).where(Mission.status == "scheduled", Mission.scheduled_at <= now)
                        .order_by(Mission.scheduled_at).limit(batch).with_for_update(skip_locked=True)).all()
        for m in due:
            events += fire(s, m, now, send_mission)
    for e in events:
        emit(e)
    return len(due)


async def run(sf: sessionmaker, send_mission, emit, interval_s: float = 5.0) -> None:
    log.info("scheduler running every %.0f s", interval_s)
    while True:
        try:
            await asyncio.to_thread(tick, sf, send_mission, emit)
        except Exception:  # noqa: BLE001
            log.exception("scheduler tick failed")
        await asyncio.sleep(interval_s)
