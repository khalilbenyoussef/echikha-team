"""RigFlight: operator-guided mission from the ESP32 stream (projection, arrival, modes, battery, instructions)."""
import time

import pytest

from agent.esp32 import Esp32Link
from agent.flight.base import AUTO, HOLD, LANDED, RTL
from agent.flight.rig import RigFlight
from agent.geo import offset
from agent.tools.fake_esp32 import FakeEsp32

LAT, LON = 35.5078, 11.0600


class StubLink:
    def __init__(self):
        self.sent = []
        self.on_message = None

    def start(self):
        pass

    def stop(self):
        pass

    def send(self, line):
        self.sent.append(line)
        return True


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def lawnmower():
    """2 lines of 40 m, 10 m apart: wp0 -> wp1 (east), wp2 -> wp3 (west)."""
    pts = [(0, 0), (0, 40), (10, 40), (10, 0)]
    return [dict(zip(("lat", "lon"), offset(LAT, LON, n, e))) for n, e in pts]


def make(**kw):
    clock = Clock()
    link = StubLink()
    rf = RigFlight("unused", link=link, clock=clock, arrive_radius_m=4.0, **kw)
    rf.upload_mission(lawnmower(), 20, 1.4)
    return rf, link, clock


def at(rf, clock, n, e, vbat=11.4, speed=1.3, heading=None, fix=3):
    """Feed one ESP32 position line at (n, e) metres from the origin and run one update."""
    clock.t += 0.2
    lat, lon = offset(LAT, LON, n, e)
    rf.rx.feed({"type": "gps", "fix": fix, "sats": 9, "hdop": 0.9, "lat": lat, "lon": lon, "speed": speed,
                "heading": heading, "vbat": vbat}, clock.t)
    rf.update(0.2)
    return rf.state()


def test_progress_is_the_projection_on_the_path_and_never_skips_a_waypoint():
    rf, _, clock = make()
    at(rf, clock, -6, -2)                      # operator 6 m from the start (radius 4 m)
    rf.start_mission()
    st = at(rf, clock, -6, -2)
    assert st.mode == AUTO and st.wp_index == 0 and st.progress == 0.0
    st = at(rf, clock, 1, 1)                   # within 4 m of wp0 -> walking line 1
    assert st.wp_index == 1
    st = at(rf, clock, 2.5, 20)                # half way, 2.5 m off the line
    assert st.progress == pytest.approx(20 / 90, abs=0.01)   # path length 40 + 10 + 40 = 90 m
    st = at(rf, clock, 0, 10)                  # GPS jumps back: progress never decreases
    assert st.progress == pytest.approx(20 / 90, abs=0.01)
    st = at(rf, clock, 30, 30)                 # far from the line (wrong way): capped at the next waypoint
    assert st.progress <= 40 / 90 + 1e-9 and st.wp_index == 1
    st = at(rf, clock, 0.5, 38)                # within the radius of wp1
    assert st.wp_index == 2 and st.progress == pytest.approx(40 / 90, abs=0.02)


def test_walking_past_the_end_of_a_line_counts_as_reached_and_last_waypoint_completes():
    rf, _, clock = make()
    at(rf, clock, 0, 0)
    rf.start_mission()
    at(rf, clock, 0, 0)
    st = at(rf, clock, 6, 45)                  # 7.8 m from wp1, but past the end and 6 m beside the line
    assert st.wp_index == 2
    at(rf, clock, 10, 40)                      # wp2
    st = at(rf, clock, 10, 1)                  # wp3: last one
    assert st.mode == LANDED and st.mission_complete and st.progress == 1.0 and not st.in_air
    assert st.instruction == "Survey complete - mission done"


def test_pause_resume_return_home_and_abort():
    rf, link, clock = make(mock_follow=True)
    at(rf, clock, -2, -2)
    rf.start_mission()
    assert link.sent[0] == "MOCK CLEAR" and link.sent[-1].startswith("MOCK GO")
    assert sum(1 for s in link.sent if s.startswith("MOCK WP")) == 5     # current position + 4 waypoints
    at(rf, clock, 0, 0)
    at(rf, clock, 0, 10)
    p = rf.state().progress
    rf.pause()
    st = at(rf, clock, 0, 30)
    assert st.mode == HOLD and st.progress == p and st.in_air and "Paused" in st.instruction
    assert link.sent[-1] == "MOCK PAUSE"
    rf.resume()
    assert link.sent[-1] == "MOCK RESUME"
    st = at(rf, clock, 0, 30)
    assert st.mode == AUTO and st.progress > p
    rf.notify("failsafe", "battery 18% < 20%")
    rf.return_home()
    st = at(rf, clock, 0, 25)
    assert st.mode == RTL and st.instruction.startswith("battery 18% < 20%: return to start")
    st = at(rf, clock, -1, -1)                 # back at the start point
    assert st.mode == LANDED and not st.mission_complete
    rf.start_mission()
    rf.land()                                  # abort
    st = at(rf, clock, 0, 0)
    assert st.mode == LANDED and st.instruction == "Mission aborted - stop here"


def test_battery_voltage_fix_status_heading_and_detection_feedback():
    rf, link, clock = make(cells=3)
    st = at(rf, clock, 0, 0, vbat=11.4, heading=None, speed=0.2)
    assert st.battery == pytest.approx(40.0) and st.battery_v == 11.4
    assert st.gps_fix == 3 and st.sats == 9 and st.heading is None and st.alt == 1.5
    rf.set_drone_model({"cells": 4, "soc_curve": [[3.0, 0], [4.0, 100]]})
    st = at(rf, clock, 0, 0, vbat=14.0)
    assert st.battery == pytest.approx(50.0)
    rf.notify("detection")
    assert link.sent[-2:] == ["BEEP 150", "LED blink"]
    rf.start_mission()
    st = at(rf, clock, 30, 30, fix=0)          # fix lost: position kept, operator told
    assert st.gps_fix == 0 and st.instruction.startswith("No GPS fix")
    assert st.instruction.endswith("(N)") or "bearing" in st.instruction


def test_instruction_guides_line_by_line():
    rf, _, clock = make()
    at(rf, clock, -10, 0)
    rf.start_mission()
    assert at(rf, clock, -10, 0).instruction == "walk to the start of line 1 - 10 m, bearing 0° (N)"
    at(rf, clock, 0, 0)
    assert "survey line 1: walk to its end - 40 m, bearing 90° (E)" in rf.state().instruction
    at(rf, clock, 0, 40)
    assert rf.state().instruction.startswith("cross to the start of line 2")
    at(rf, clock, 10, 40)
    assert rf.state().instruction.startswith("survey line 2: walk to its end")


def test_snapshot_restore_resumes_paused_for_the_operator():
    rf, _, clock = make()
    at(rf, clock, 0, 0)
    rf.start_mission()
    at(rf, clock, 0, 0)
    at(rf, clock, 0, 20)
    snap = rf.snapshot()
    rf2, _, clock2 = make()
    rf2.restore(snap)
    assert rf2.mode == HOLD and rf2.wp == 1 and rf2.progress_m == pytest.approx(20, abs=0.5)
    rf2.resume()
    assert rf2.mode == AUTO


def test_full_hardware_path_mock_walker_follows_the_mission():
    """Real Esp32Link over a socket to the fake bridge; the MOCK walker walks the plan at 10 m/s."""
    fake = FakeEsp32(port=0, fix=False, vbat=12.0).start()        # indoors: no fix until the mock walks
    link = Esp32Link("socket://127.0.0.1:{}".format(fake.port), reconnect_s=0.2)
    rf = RigFlight("unused", link=link, mock_follow=True, walk_speed_ms=10.0, arrive_radius_m=4.0)
    rf.upload_mission(lawnmower(), 20, 1.4)
    rf.start()
    try:
        t0 = time.time()
        while not link.connected and time.time() - t0 < 5:
            time.sleep(0.05)
        rf.start_mission()
        seen_progress = []
        while time.time() - t0 < 25:
            rf.update(0.1)
            st = rf.state()
            seen_progress.append(st.progress)
            if st.mission_complete:
                break
            time.sleep(0.1)
        assert st.mission_complete and st.mode == LANDED, "mock walk did not complete the mission"
        assert st.mock is True and st.battery_v is not None and 0 < st.battery < 100
        assert all(b >= a for a, b in zip(seen_progress, seen_progress[1:]))
        assert any(c.startswith("MOCK GO") for c in fake.commands)
    finally:
        rf.stop()
        fake.stop()
