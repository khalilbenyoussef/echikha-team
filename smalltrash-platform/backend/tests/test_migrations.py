"""Alembic migrations: a new database ends up exactly like the models; a pre-Alembic database is stamped and kept."""
import os
import uuid

import pytest
from sqlalchemy import create_engine, inspect, text

TEST_DB = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set (needs PostGIS)")


@pytest.fixture()
def scratch_engine():
    base = TEST_DB.rsplit("/", 1)[0]
    name = "smalltrash_migr_" + uuid.uuid4().hex[:8]
    admin = create_engine(f"{base}/postgres", isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    eng = create_engine(f"{base}/{name}")
    yield eng
    eng.dispose()
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def alembic_cfg(conn):
    from alembic.config import Config

    from app.db import BACKEND_DIR

    cfg = Config(os.path.join(BACKEND_DIR, "alembic.ini"))
    cfg.set_main_option("script_location", os.path.join(BACKEND_DIR, "migrations"))
    cfg.attributes["connection"] = conn
    return cfg


def test_new_database_matches_the_models(scratch_engine):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app import models  # noqa: F401
    from app.db import Base, alembic_include_object, init_db

    init_db(scratch_engine)
    with scratch_engine.connect() as conn:
        mc = MigrationContext.configure(conn, opts={"include_object": alembic_include_object, "compare_type": True})
        diffs = compare_metadata(mc, Base.metadata)
    assert diffs == [], f"models and migrations disagree: {diffs}"


def test_pre_alembic_database_is_stamped_and_its_data_kept(scratch_engine):
    from alembic import command

    from app.db import init_db

    with scratch_engine.begin() as conn:                     # schema as created before Alembic existed
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        command.upgrade(alembic_cfg(conn), "0001_baseline")
        conn.execute(text("DROP TABLE alembic_version"))
        conn.execute(text("INSERT INTO drones (id, state, online) VALUES ('drone-01', 'online', true)"))
        conn.execute(text(
            "INSERT INTO missions (id, name, status, polygon, waypoints, altitude_m, speed_ms, overlap, hfov_deg, "
            "line_spacing_m, footprint_m, n_lines, distance_m, est_time_s, est_battery_pct, area_m2, "
            "duplicates_ignored) VALUES (gen_random_uuid(), 'old mission', 'done', "
            "ST_GeomFromText('POLYGON((11 35,11.001 35,11.001 35.001,11 35))', 4326), '[]', 20, 8, 0.3, 68.9, "
            "19, 27, 4, 1200, 180, 12, 17800, 3)"))
    init_db(scratch_engine)
    with scratch_engine.connect() as conn:
        assert conn.scalar(text("SELECT name FROM missions")) == "old mission"
        assert conn.scalar(text("SELECT state FROM drones WHERE id = 'drone-01'")) == "online"
        head = conn.scalar(text("SELECT version_num FROM alembic_version"))
        cols = {c["name"] for c in inspect(conn).get_columns("drones")}
    from alembic.script import ScriptDirectory

    assert head == ScriptDirectory.from_config(alembic_cfg(None)).get_current_head()
    assert {"battery_v", "gps_fix", "instruction"} <= cols
