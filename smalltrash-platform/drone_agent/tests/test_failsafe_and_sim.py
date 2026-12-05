import pytest

from agent.failsafe import Failsafe
from agent.flight.base import AUTO, HOLD, LANDED, RTL, VehicleState
from agent.flight.sim import ENDURANCE_S, SimFlight
from agent.geo import Geofence, distance_m, offset

LAT, LON = 35.5078, 11.0600


def state(lat=LAT, lon=LON, battery=80.0, mode=AUTO, in_air=True):
    return VehicleState(lat, lon, 20.0, 0.0, 8.0, battery, mode, in_air, 0.5, 3, 100.0, False)


def fence():
    ring = [[p[1], p[0]] for p in (offset(LAT, LON, dn, de) for dn, de in
                                   [(0, 0), (0, 200), (60, 200), (60, 0), (0, 0)])]
    return Geofence(ring, 50)


def test_link_loss_alone_never_triggers_rtl():
    fs = Failsafe(20)
    assert fs.evaluate(state(), link_connected=False) is None


def test_low_battery_returns_home():
    fs = Failsafe(20)
    action, reason = fs.evaluate(state(battery=19.5), link_connected=True)
    assert action == "RTL" and "battery" in reason
    assert fs.evaluate(state(battery=10, mode=RTL), True) is None   # already returning


def test_geofence_breach_after_entering_the_zone():
    fs = Failsafe(20)
    fs.reset(fence())
    outside = offset(LAT, LON, 60 + 80, 100)
    assert fs.evaluate(state(*outside), True) is None               # transit from home: fence not armed yet
    assert fs.evaluate(state(*offset(LAT, LON, 30, 100)), True) is None   # enters the zone -> armed
    assert fs.evaluate(state(*offset(LAT, LON, 60 + 30, 100)), True) is None   # within the 50 m buffer
    action, reason = fs.evaluate(state(*outside), True)
    assert action == "RTL" and "geofence" in reason


def run(sim, seconds, dt=0.1):
    for _ in range(int(seconds / dt)):
        sim.update(dt)


def test_sim_flies_the_mission_and_lands_home():
    home = offset(LAT, LON, -20, -20)
    sim = SimFlight(*home)
    wps = [dict(zip(("lat", "lon"), offset(LAT, LON, dn, de))) for dn, de in [(0, 0), (0, 100), (20, 100), (20, 0)]]
    sim.upload_mission(wps, 20, 8)
    sim.start_mission()
    progress, t = [], 0.0
    while sim.mode != LANDED and t < 600:
        sim.update(0.1)
        t += 0.1
        progress.append(sim.state().progress)
    st = sim.state()
    assert st.mode == LANDED and st.mission_complete and st.progress == 1.0
    assert distance_m(st.lat, st.lon, *home) < 1.0
    assert all(b >= a - 1e-9 for a, b in zip(progress, progress[1:]))     # progress never goes back
    assert 100 - st.battery == pytest.approx(t / ENDURANCE_S * 100, rel=0.02)
    assert st.odometer_m > 240                                             # 220 m path + transit


def test_sim_hold_stops_and_resume_continues():
    sim = SimFlight(LAT, LON)
    sim.upload_mission([{"lat": LAT, "lon": LON}, dict(zip(("lat", "lon"), offset(LAT, LON, 0, 300)))], 20, 8)
    sim.start_mission()
    run(sim, 20)
    sim.pause()
    run(sim, 3)
    p = (sim.lat, sim.lon)
    run(sim, 5)
    assert sim.mode == HOLD and distance_m(p[0], p[1], sim.lat, sim.lon) < 0.01
    sim.resume()
    run(sim, 5)
    assert sim.mode == AUTO and distance_m(p[0], p[1], sim.lat, sim.lon) > 5


def test_sim_fits_a_charged_battery_before_each_take_off():
    """Back-to-back demo flights must not drain the simulated pack into the low-battery failsafe."""
    sim = SimFlight(LAT, LON, battery_start=100.0)
    sim.upload_mission([{"lat": LAT, "lon": LON}, dict(zip(("lat", "lon"), offset(LAT, LON, 0, 100)))], 20, 8)
    sim.battery = 25.0                      # restored from the previous flight's snapshot
    sim.start_mission()
    assert sim.battery == 100.0
    run(sim, 30)
    sim.pause()
    drained = sim.battery
    sim.start_mission()                     # resume from HOLD: same pack, no swap mid-air
    assert sim.battery == pytest.approx(drained) and sim.mode != LANDED
