"""ESP32 bridge link: voltage -> SoC, line parser, receiver state, reconnect against the fake bridge (socket://)."""
import math
import time

import pytest

from agent.battery import DEFAULT_LIPO_CURVE, soc_from_voltage, voltage_from_soc
from agent.esp32 import FIX_TIMEOUT_S, Esp32Link, GpsReceiver, parse_line
from agent.tools.fake_esp32 import FakeEsp32

GOOD = ('{"type":"gps","ms":123456,"fix":3,"sats":8,"hdop":1.1,"lat":35.50712,"lon":11.06021,"alt":12.4,'
        '"speed":0.8,"course":92.0,"heading":90.5,"vbat":11.87,"vbat_raw_mv":2374}')


# ------------------------------------------------------------------ voltage -> state of charge
@pytest.mark.parametrize("pack_v,cells,expected", [
    (12.60, 3, 100.0),     # full 3S
    (11.40, 3, 40.0),      # 3.80 V/cell
    (11.10, 3, 12.5),      # 3.70 V/cell, between 3.69 (10 %) and 3.71 (15 %)
    (9.00, 3, 0.0),        # below the curve
    (13.50, 3, 100.0),     # above the curve (charger still connected)
    (15.36, 4, 50.0),      # 4S at 3.84 V/cell
])
def test_soc_from_voltage(pack_v, cells, expected):
    assert soc_from_voltage(pack_v, cells) == pytest.approx(expected, abs=0.01)


def test_soc_unknown_voltage_is_nan_and_bad_curve_falls_back_to_lipo():
    assert math.isnan(soc_from_voltage(None, 3))
    assert math.isnan(soc_from_voltage(0.0, 3))
    assert soc_from_voltage(11.4, 3, [[4.2, 100]]) == pytest.approx(40.0)          # one point: invalid
    assert soc_from_voltage(11.4, 3, [[3.0, 0], [3.0, 50]]) == pytest.approx(40.0)  # not increasing: invalid
    custom = [[3.0, 0], [4.0, 100]]                                               # linear test curve
    assert soc_from_voltage(10.5, 3, custom) == pytest.approx(50.0)


def test_voltage_from_soc_is_the_inverse():
    for soc in (0, 7.5, 20, 42, 66.6, 90, 100):
        assert soc_from_voltage(voltage_from_soc(soc, 4), 4) == pytest.approx(soc, abs=0.01)
    assert voltage_from_soc(100, 3) == pytest.approx(DEFAULT_LIPO_CURVE[-1][0] * 3)


# ------------------------------------------------------------------ parser
def test_parse_good_lines():
    d = parse_line(GOOD.encode() + b"\r\n")
    assert d["type"] == "gps" and d["lat"] == 35.50712 and d["vbat"] == 11.87
    assert parse_line('{"type":"hb","fix":0,"sats":3}')["fix"] == 0
    assert parse_line('{"type":"ack","cmd":"BEEP","ok":true,"msg":"beep 150 ms"}')["ok"] is True


@pytest.mark.parametrize("raw", [
    b"\x00\xff\xfe garbage", b"ets Jun  8 2016 00:22:57 rst:0x1 (POWERON_RESET)", b'{"type":"gps","lat":35.5',
    b'{"no_type":1}', b'{"type":"weather"}', b"[1,2,3]", b"", b"   ", b"{not json}", "\udcff", None, 42,
])
def test_parse_rejects_garbage(raw):
    assert parse_line(raw) is None


# ------------------------------------------------------------------ receiver state
def test_lines_without_fix_report_status_but_never_move_the_position():
    rx = GpsReceiver()
    rx.feed(parse_line(GOOD), now=100.0)
    s = rx.snapshot(100.1)
    assert s.has_fix and s.fix == 3 and (s.lat, s.lon) == (35.50712, 11.06021) and s.heading == 90.5
    rx.feed({"type": "gps", "fix": 0, "sats": 2, "lat": 0.0, "lon": 0.0, "vbat": 11.8}, now=100.2)
    rx.feed({"type": "gps", "fix": 3, "sats": 9, "lat": None, "lon": None}, now=100.3)
    rx.feed({"type": "hb", "fix": 0, "sats": 1, "vbat": 11.7}, now=100.4)
    s = rx.snapshot(100.5)
    assert (s.lat, s.lon) == (35.50712, 11.06021)        # position untouched
    assert s.fix == 0 and s.sats == 1 and not s.has_fix   # status updated
    assert s.vbat == 11.7


def test_fix_expires_and_a_silent_bridge_reports_no_fix():
    rx = GpsReceiver()
    rx.feed(parse_line(GOOD), now=10.0)
    assert rx.snapshot(10.0 + FIX_TIMEOUT_S - 0.1).has_fix
    s = rx.snapshot(10.0 + FIX_TIMEOUT_S + 0.1)
    assert not s.has_fix and s.speed == 0.0 and s.heading is None
    rx.feed({"type": "hb", "fix": 3, "sats": 7}, now=11.0)
    s = rx.snapshot(11.0 + FIX_TIMEOUT_S * 2 + 1)        # nothing at all since: unplugged
    assert s.fix == 0 and s.sats == 0


# ------------------------------------------------------------------ link: real socket, fake bridge
def wait(cond, timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_link_reads_lines_sends_commands_and_reconnects_after_unplug():
    fake = FakeEsp32(port=0, fix=True, garbage=True).start()
    rx = GpsReceiver()
    link = Esp32Link("socket://127.0.0.1:{}".format(fake.port), on_message=rx.feed, reconnect_s=0.2)
    link.start()
    try:
        assert wait(lambda: rx.snapshot().has_fix), "no fix received from the fake bridge"
        assert link.send("BEEP 150") and wait(lambda: "BEEP 150" in fake.commands)
        assert wait(lambda: link.lines_bad > 0, 10), "garbage lines must be counted and skipped"
        before = link.connects
        fake.drop_client()                                    # "unplug" the USB cable
        assert wait(lambda: link.connects > before, 6), "link did not reconnect"
        n = rx.lines
        assert wait(lambda: rx.lines > n + 5), "no data after reconnect"
    finally:
        link.stop()
        fake.stop()


def test_link_retries_while_the_port_does_not_exist():
    link = Esp32Link("socket://127.0.0.1:9", reconnect_s=0.1)   # nothing listens on port 9
    link.start()
    time.sleep(0.4)
    assert not link.connected and not link.send("BEEP 1")
    link.stop()
