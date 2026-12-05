"""Database engine / session helpers (SQLAlchemy 2, sync driver psycopg 3)."""
import logging
import os
import time
from collections.abc import Iterator

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_settings

log = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def make_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20)


engine = make_engine(get_settings().database_url)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = "0001_baseline"
MIGRATION_LOCK = 727274   # pg advisory lock id: one migrator at a time


def alembic_include_object(obj, name, type_, reflected, compare_to):
    """What Alembic compares: our tables only (not PostGIS' spatial_ref_sys / tiger tables) and not GeoAlchemy2's
    spatial indexes (idx_<table>_<column>, created explicitly as GIST indexes by the migrations)."""
    if type_ == "table" and reflected and compare_to is None:
        return False
    if type_ == "index" and name and name.startswith("idx_"):
        return False
    return True


def run_migrations(eng: Engine) -> None:
    """Alembic upgrade to head. A database created before Alembic (tables, no alembic_version) is stamped at the
    baseline first, so its data is kept and only the newer migrations run."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(os.path.join(BACKEND_DIR, "alembic.ini"))
    cfg.set_main_option("script_location", os.path.join(BACKEND_DIR, "migrations"))
    with eng.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": MIGRATION_LOCK})
        cfg.attributes["connection"] = conn
        tables = set(inspect(conn).get_table_names())
        if "alembic_version" not in tables and "missions" in tables:
            log.info("existing database without migration history: stamping %s (data kept)", BASELINE)
            command.stamp(cfg, BASELINE)
        command.upgrade(cfg, "head")


def init_db(eng: Engine = engine, retries: int = 30) -> None:
    """PostGIS extension + Alembic migrations (idempotent). Retries while Postgres starts."""
    for attempt in range(retries):
        try:
            with eng.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            log.warning("database not ready (%s), retrying...", exc.__class__.__name__)
            time.sleep(2)
    run_migrations(eng)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
