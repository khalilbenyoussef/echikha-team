"""Baseline: the schema as it was before Alembic (created by metadata.create_all).

A database that already has these tables but no alembic_version is *stamped* at this revision by
app.db.run_migrations (nothing is recreated, data is kept). A new database gets them created here.

Revision ID: 0001_baseline
Revises:
"""
import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geometry
from sqlalchemy.dialects import postgresql

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def _gist(table: str, column: str) -> None:
    op.create_index(f"idx_{table}_{column}", table, [column], postgresql_using="gist")


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")

    op.create_table(
        "drones",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("online", sa.Boolean(), nullable=False),
        sa.Column("mission_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_status_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lat", sa.Float(), nullable=True),
        sa.Column("lon", sa.Float(), nullable=True),
        sa.Column("alt", sa.Float(), nullable=True),
        sa.Column("heading", sa.Float(), nullable=True),
        sa.Column("speed", sa.Float(), nullable=True),
        sa.Column("battery", sa.Float(), nullable=True),
        sa.Column("progress", sa.Float(), nullable=True),
        sa.Column("mode", sa.String(16), nullable=True),
    )

    op.create_table(
        "missions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("drone_id", sa.String(64), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("polygon", Geometry("POLYGON", srid=4326, spatial_index=False), nullable=False),
        sa.Column("path", Geometry("LINESTRING", srid=4326, spatial_index=False), nullable=True),
        sa.Column("waypoints", postgresql.JSONB(), nullable=False),
        sa.Column("altitude_m", sa.Float(), nullable=False),
        sa.Column("speed_ms", sa.Float(), nullable=False),
        sa.Column("overlap", sa.Float(), nullable=False),
        sa.Column("hfov_deg", sa.Float(), nullable=False),
        sa.Column("line_spacing_m", sa.Float(), nullable=False),
        sa.Column("footprint_m", sa.Float(), nullable=False),
        sa.Column("n_lines", sa.Integer(), nullable=False),
        sa.Column("distance_m", sa.Float(), nullable=False),
        sa.Column("est_time_s", sa.Float(), nullable=False),
        sa.Column("est_battery_pct", sa.Float(), nullable=False),
        sa.Column("area_m2", sa.Float(), nullable=False),
        sa.Column("duplicates_ignored", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_missions_status", "missions", ["status"])
    _gist("missions", "polygon")
    _gist("missions", "path")

    op.create_table(
        "detections",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("seq", sa.BigInteger(), nullable=False),
        sa.Column("drone_id", sa.String(64), nullable=False),
        sa.Column("mission_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cls", sa.String(32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("geom", Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("lat", sa.Float(), nullable=False),
        sa.Column("lon", sa.Float(), nullable=False),
        sa.Column("size_m", sa.Float(), nullable=True),
        sa.Column("drone_lat", sa.Float(), nullable=True),
        sa.Column("drone_lon", sa.Float(), nullable=True),
        sa.Column("drone_alt", sa.Float(), nullable=True),
        sa.Column("drone_heading", sa.Float(), nullable=True),
        sa.Column("image_key", sa.String(300), nullable=True),
        sa.Column("late", sa.Boolean(), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    for col in ("drone_id", "mission_id", "ts", "cls"):
        op.create_index(f"ix_detections_{col}", "detections", [col])
    _gist("detections", "geom")

    op.create_table(
        "telemetry",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("drone_id", sa.String(64), nullable=False),
        sa.Column("mission_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("geom", Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("lat", sa.Float(), nullable=False),
        sa.Column("lon", sa.Float(), nullable=False),
        sa.Column("alt", sa.Float(), nullable=True),
        sa.Column("heading", sa.Float(), nullable=True),
        sa.Column("speed", sa.Float(), nullable=True),
        sa.Column("battery", sa.Float(), nullable=True),
        sa.Column("progress", sa.Float(), nullable=True),
        sa.Column("mode", sa.String(16), nullable=True),
        sa.Column("source", sa.String(8), nullable=False),
    )
    op.create_index("ix_telemetry_drone_ts", "telemetry", ["drone_id", "ts"])
    op.create_index("ix_telemetry_mission_ts", "telemetry", ["mission_id", "ts"])
    _gist("telemetry", "geom")


def downgrade() -> None:
    for t in ("telemetry", "detections", "missions", "drones"):
        op.drop_table(t)
