"""Rig telemetry: pack voltage, GPS fix quality, mock flag and operator instruction (all optional MQTT fields).

Revision ID: 0002_rig_telemetry
Revises: 0001_baseline
"""
import sqlalchemy as sa
from alembic import op

revision = "0002_rig_telemetry"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("drones", sa.Column("battery_v", sa.Float(), nullable=True))
    op.add_column("drones", sa.Column("gps_fix", sa.Integer(), nullable=True))
    op.add_column("drones", sa.Column("sats", sa.Integer(), nullable=True))
    op.add_column("drones", sa.Column("hdop", sa.Float(), nullable=True))
    op.add_column("drones", sa.Column("mock", sa.Boolean(), nullable=True))
    op.add_column("drones", sa.Column("instruction", sa.String(300), nullable=True))
    op.add_column("telemetry", sa.Column("battery_v", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("telemetry", "battery_v")
    for c in ("instruction", "mock", "hdop", "sats", "gps_fix", "battery_v"):
        op.drop_column("drones", c)
