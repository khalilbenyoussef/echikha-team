"""Accounts, roles and fleet: users, refresh tokens, drone models, drone ownership / credentials, mission owner.

Existing rows are kept: drones and missions get NULL owners here; app.seed assigns the existing missions to the
seeded admin at start-up.

Revision ID: 0003_accounts_fleet
Revises: 0002_rig_telemetry
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_accounts_fleet"
down_revision = "0002_rig_telemetry"
branch_labels = None
depends_on = None

UUID = postgresql.UUID(as_uuid=True)


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("email", sa.String(254), nullable=False, unique=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("password_changed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "refresh_tokens",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("user_id", UUID, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("family", UUID, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_refresh_tokens_user_id", "refresh_tokens", ["user_id"])
    op.create_index("ix_refresh_tokens_family", "refresh_tokens", ["family"])

    op.create_table(
        "drone_models",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(100), nullable=False, unique=True),
        sa.Column("chemistry", sa.String(16), nullable=False),
        sa.Column("cells", sa.Integer(), nullable=False),
        sa.Column("capacity_mah", sa.Integer(), nullable=False),
        sa.Column("nominal_v", sa.Float(), nullable=False),
        sa.Column("soc_curve", postgresql.JSONB(), nullable=False),
        sa.Column("usable_pct", sa.Float(), nullable=False),
        sa.Column("reserve_pct", sa.Float(), nullable=False),
        sa.Column("hover_power_w", sa.Float(), nullable=False),
        sa.Column("cruise_power", postgresql.JSONB(), nullable=False),
        sa.Column("takeoff_climb_wh", sa.Float(), nullable=False),
        sa.Column("landing_wh", sa.Float(), nullable=False),
        sa.Column("turn_s", sa.Float(), nullable=False),
        sa.Column("max_speed_ms", sa.Float(), nullable=False),
        sa.Column("max_altitude_m", sa.Float(), nullable=False),
        sa.Column("camera_hfov_deg", sa.Float(), nullable=False),
        sa.Column("max_wind_ms", sa.Float(), nullable=True),
        sa.Column("correction_factor", sa.Float(), nullable=False),
        sa.Column("calibration_reset_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )

    op.add_column("drones", sa.Column("serial_number", sa.String(64), nullable=True))
    op.create_unique_constraint("drones_serial_number_key", "drones", ["serial_number"])
    op.add_column("drones", sa.Column("name", sa.String(100), nullable=True))
    op.add_column("drones", sa.Column("model_id", sa.Integer(), nullable=True))
    op.create_foreign_key("drones_model_id_fkey", "drones", "drone_models", ["model_id"], ["id"], ondelete="RESTRICT")
    op.add_column("drones", sa.Column("owner_id", UUID, nullable=True))
    op.create_foreign_key("drones_owner_id_fkey", "drones", "users", ["owner_id"], ["id"], ondelete="SET NULL")
    op.create_index("ix_drones_owner_id", "drones", ["owner_id"])
    op.add_column("drones", sa.Column("claim_code_hash", sa.String(255), nullable=True))
    op.add_column("drones", sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("drones", sa.Column("api_token_hash", sa.String(64), nullable=True))
    op.add_column("drones", sa.Column("managed", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.alter_column("drones", "managed", server_default=None)
    op.add_column("drones", sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
    op.alter_column("drones", "enabled", server_default=None)
    op.add_column("drones", sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                                      nullable=True))

    op.add_column("missions", sa.Column("owner_id", UUID, nullable=True))
    op.create_foreign_key("missions_owner_id_fkey", "missions", "users", ["owner_id"], ["id"], ondelete="SET NULL")
    op.create_index("ix_missions_owner_id", "missions", ["owner_id"])


def downgrade() -> None:
    op.drop_index("ix_missions_owner_id", "missions")
    op.drop_constraint("missions_owner_id_fkey", "missions", type_="foreignkey")
    op.drop_column("missions", "owner_id")
    op.drop_index("ix_drones_owner_id", "drones")
    op.drop_constraint("drones_owner_id_fkey", "drones", type_="foreignkey")
    op.drop_constraint("drones_model_id_fkey", "drones", type_="foreignkey")
    op.drop_constraint("drones_serial_number_key", "drones", type_="unique")
    for c in ("created_at", "enabled", "managed", "api_token_hash", "claimed_at", "claim_code_hash", "owner_id",
              "model_id", "name", "serial_number"):
        op.drop_column("drones", c)
    op.drop_table("drone_models")
    op.drop_table("refresh_tokens")
    op.drop_table("users")
