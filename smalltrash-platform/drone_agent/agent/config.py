"""Agent configuration, from environment variables only (12-factor; same code on PC and Jetson)."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None or v.strip() == "" else v.strip()


def _bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # identity / links
    drone_id: str = "drone-01"
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_username: str = ""            # defaults to drone_id (the broker ACL relies on it)
    mqtt_password: str = ""
    mqtt_tls: bool = False
    mqtt_ca_cert: str = ""
    mqtt_keepalive: int = 15
    api_url: str = "http://localhost:8000"   # backend, for presigned upload URLs
    drone_token: str = ""
    s3_upload_base: str = ""           # e.g. http://server:8080/s3 when MinIO is only reachable via the proxy

    # storage
    data_dir: str = "./agent_data"

    # hardware abstraction
    simulated: bool = True             # enables the demo kill switch (sim_network_loss)
    demo_kill_switch: bool = False     # also accept sim_network_loss on real hardware (jury demo of the rig)
    flight: str = "sim"                # sim | rig | mavsdk
    mavsdk_address: str = "serial:///dev/ttyTHS1:921600"
    camera: str = "dataset"            # dataset | opencv
    camera_source: str = "0"           # opencv: /dev/video0, device index or GStreamer pipeline
    camera_width: int = 1280           # opencv capture size (V4L2 webcams)
    camera_height: int = 720

    # rig (ESP32 GPS bridge + Jetson, carried by an operator)
    serial_port: str = "/dev/ttyUSB0"  # or socket://127.0.0.1:7777 for agent.tools.fake_esp32
    serial_baud: int = 115200
    arrive_radius_m: float = 4.0
    camera_height_m: float = 1.5       # hand-held camera looking down
    battery_cells: int = 3             # used until the mission brings the drone model
    rig_mock_follow: bool = False      # make the ESP32 MOCK walker follow the planned path (indoor demo)
    rig_walk_speed: float = 1.4        # m/s of that mock walk

    # perception
    dataset_dir: str = "../data/Data/valid"
    model_path: str = "../archive/drone_version/out/best.pt"
    onnx_path: str = "../archive/drone_version/out/best.onnx"
    detector: str = "auto"             # auto | ultralytics | onnx | gt
    conf_threshold: float = 0.25
    capture_every_m: float = 15.0
    capture_every_s: float = 0.0       # > 0: also capture on a timer (walking rig, webcam)

    # camera geometry (default: 1/2.3" sensor, 4.5 mm lens, 4K frames); CAMERA_HFOV_DEG > 0 overrides sensor/focal
    camera_hfov_deg: float = 0.0
    sensor_width_mm: float = 6.17
    focal_mm: float = 4.5
    frame_width_px: int = 3840
    frame_height_px: int = 2160

    # flight / failsafe
    telemetry_hz: float = 2.0
    home_lat: float = 35.50795
    home_lon: float = 11.05905
    battery_rtl_pct: float = 20.0
    geofence_buffer_m: float = 50.0

    # simulator only
    sim_speedup: float = 1.0
    sim_battery_start: float = 100.0
    sim_duplicate_on_reconnect: int = 0

    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Config":
        kwargs = {}
        for f in fields(cls):
            name = f.name.upper()
            default = f.default
            if isinstance(default, bool):
                kwargs[f.name] = _bool(name, default)
            elif isinstance(default, int):
                kwargs[f.name] = int(float(_env(name, str(default))))
            elif isinstance(default, float):
                kwargs[f.name] = float(_env(name, str(default)))
            else:
                kwargs[f.name] = _env(name, str(default))
        cfg = cls(**kwargs)
        if not cfg.mqtt_username:
            cfg.mqtt_username = cfg.drone_id
        return cfg

    # topics
    def topic(self, leaf: str) -> str:
        return "drones/{}/{}".format(self.drone_id, leaf)
