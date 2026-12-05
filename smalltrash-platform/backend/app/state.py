"""Process-wide singletons wired in main.py (kept here to avoid import cycles)."""
from __future__ import annotations

from . import calibration
from .config import get_settings
from .db import SessionLocal
from .dynsec import DynSec
from .ingest import Ingestor
from .mqtt_service import MqttService
from .ratelimit import FailureLimiter
from .ws_hub import Audience, hub

settings = get_settings()
ingestor = Ingestor(SessionLocal, hub.emit, store_every_s=settings.telemetry_store_every_s)
mqtt_service = MqttService(settings, ingestor, hub.emit)
ingestor.publish_cmd = mqtt_service.send_cmd
ingestor.on_finished = lambda mission_id: calibration.record(SessionLocal, mission_id)
dynsec = DynSec(mqtt_service)
mqtt_service.on_control = dynsec.on_response
hub.audience = Audience(SessionLocal)

login_limiter = FailureLimiter(settings.login_max_failures, settings.login_window_s)        # per e-mail + IP
login_ip_limiter = FailureLimiter(settings.login_max_failures * 4, settings.login_window_s)   # per IP
claim_limiter = FailureLimiter(10, 900)
