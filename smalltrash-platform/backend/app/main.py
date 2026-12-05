"""SmallTrash-Net drone platform - FastAPI entry point."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from .db import SessionLocal, init_db
from . import scheduler
from .routers import auth, detections, drone_models, drones, images, missions, notifications, stats, users, ws
from .seed import register_drones, seed_accounts, seed_demo, seed_models
from .state import mqtt_service, settings
from .storage import get_storage
from .ws_hub import hub

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("smalltrash")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(init_db)
    await asyncio.to_thread(get_storage().ensure_bucket)
    await asyncio.to_thread(seed_accounts)
    await asyncio.to_thread(seed_models)
    await asyncio.to_thread(register_drones)
    if settings.seed_demo:
        await asyncio.to_thread(seed_demo)
    hub.loop = asyncio.get_running_loop()
    mqtt_service.start()
    sched = (asyncio.create_task(scheduler.run(SessionLocal, mqtt_service.send_mission, hub.emit,
                                               settings.scheduler_interval_s))
             if settings.scheduler_enabled else None)
    log.info("backend ready")
    yield
    if sched is not None:
        sched.cancel()
    mqtt_service.stop()


app = FastAPI(title="SmallTrash-Net drone platform", version="1.0.0", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])

for r in (auth, users, drone_models, missions, drones, detections, images, stats, notifications, ws):
    app.include_router(r.router)


@app.get("/api/health")
def health():
    try:
        with SessionLocal() as s:
            s.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    return {"status": "ok" if db_ok else "degraded", "db": db_ok, "mqtt": mqtt_service.connected}


@app.get("/api/health/full")
def health_full():
    return {**health(), "s3": get_storage().ping()}
