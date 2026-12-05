"""Energy calibration: after a finished mission, the energy measured from the pack voltages (start / end, through
the model's SoC curve) is compared with the energy the model predicts for that mission (correction factor 1).
The model's correction factor becomes the median ratio measured / predicted of its last 10 missions (since the
admin's last reset), so feasibility checks follow what the real airframe actually draws.
"""
from __future__ import annotations

import logging
import statistics
from dataclasses import replace
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .battery import soc_from_voltage
from .energy import Model, evaluate
from .models import Drone, DroneModel, EnergyCalibration, Mission, Telemetry

log = logging.getLogger("calibration")

WINDOW = 10
AIR_MODES = ("TAKEOFF", "AUTO", "HOLD", "RTL", "LAND")
MIN_DROP_PCT = 1.0          # below this the voltage step is noise
RATIO_RANGE = (0.3, 3.0)    # outside: a bad sample (pack swapped mid-flight, sensor glitch...), ignored


def refresh_factor(s: Session, dm: DroneModel) -> float:
    q = select(EnergyCalibration.ratio).where(EnergyCalibration.model_id == dm.id)
    if dm.calibration_reset_at is not None:
        q = q.where(EnergyCalibration.created_at > dm.calibration_reset_at)
    ratios = s.scalars(q.order_by(EnergyCalibration.created_at.desc(), EnergyCalibration.id.desc()).limit(WINDOW)).all()
    dm.correction_factor = round(statistics.median(ratios), 3) if ratios else 1.0
    return dm.correction_factor


def record(sf: sessionmaker, mission_id) -> EnergyCalibration | None:
    """Store predicted vs measured Wh for a finished mission and update its model's correction factor."""
    with sf() as s, s.begin():
        m = s.get(Mission, mission_id)
        if m is None or m.status != "done" or not m.drone_id or not m.waypoints:
            return None
        drone = s.get(Drone, m.drone_id)
        dm = s.get(DroneModel, drone.model_id) if drone is not None and drone.model_id else None
        if dm is None or s.scalar(select(EnergyCalibration.id).where(EnergyCalibration.mission_id == m.id)):
            return None
        rows = s.execute(select(Telemetry.battery_v, Telemetry.lat, Telemetry.lon)
                         .where(Telemetry.mission_id == m.id, Telemetry.battery_v.is_not(None),
                                Telemetry.mode.in_(AIR_MODES))
                         .order_by(Telemetry.ts, Telemetry.id)).all()
        if len(rows) < 2:
            return None
        soc0 = soc_from_voltage(rows[0].battery_v, dm.cells, dm.soc_curve)
        soc1 = soc_from_voltage(rows[-1].battery_v, dm.cells, dm.soc_curve)
        if soc0 != soc0 or soc1 != soc1 or soc0 - soc1 < MIN_DROP_PCT:
            return None
        raw = replace(Model.of(dm), correction_factor=1.0)
        measured = (soc0 - soc1) / 100.0 * raw.pack_wh * raw.usable_pct / 100.0
        predicted = evaluate(raw, m.waypoints, m.speed_ms, m.area_m2, m.altitude_m, soc0,
                             (rows[0].lat, rows[0].lon)).needed_wh
        ratio = measured / predicted if predicted > 0 else 0.0
        if not RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]:
            log.info("mission %s: ratio %.2f out of range, not used for calibration", m.id, ratio)
            return None
        c = EnergyCalibration(model_id=dm.id, mission_id=m.id, drone_id=m.drone_id, predicted_wh=round(predicted, 2),
                              measured_wh=round(measured, 2), ratio=round(ratio, 3), start_v=rows[0].battery_v,
                              end_v=rows[-1].battery_v, created_at=datetime.now(timezone.utc))
        s.add(c)
        s.flush()
        cf = refresh_factor(s, dm)
        log.info("mission %s on %s: predicted %.1f Wh, measured %.1f Wh (x%.2f) -> %s correction factor %.3f",
                 m.id, m.drone_id, predicted, measured, ratio, dm.name, cf)
        return c


def calibration_dict(c: EnergyCalibration, used: bool) -> dict:
    return {"id": c.id, "mission_id": str(c.mission_id) if c.mission_id else None, "drone_id": c.drone_id,
            "predicted_wh": c.predicted_wh, "measured_wh": c.measured_wh, "ratio": c.ratio, "start_v": c.start_v,
            "end_v": c.end_v, "created_at": c.created_at.isoformat() if c.created_at else None, "used": used}
