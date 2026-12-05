"""Scheduled missions (time, repeat, reason when missed) and per-user notifications.

Existing missions are kept untouched (no schedule, repeat = 'none').

Revision ID: 0004_scheduling
Revises: 0003_accounts_fleet
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004_scheduling"
down_revision = "0003_accounts_fleet"
branch_labels = None
depends_on = None

UUID = postgresql.UUID(as_uuid=True)


def upgrade() -> None:
    op.add_column("missions", sa.Column("scheduled_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("missions", sa.Column("repeat", sa.String(8), server_default="none", nullable=False))
    op.add_column("missions", sa.Column("repeat_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column("missions", sa.Column("status_reason", sa.String(300), nullable=True))
    op.add_column("missions", sa.Column("autostart", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.create_index("ix_missions_scheduled_at", "missions", ["scheduled_at"])
    op.create_table(
        "notifications",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("user_id", UUID, sa.ForeignKey("users.id", ondelete="CASCADE", name="notifications_user_id_fkey"),
                  nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("body", sa.String(500), nullable=False, server_default=""),
        sa.Column("mission_id", UUID, sa.ForeignKey("missions.id", ondelete="SET NULL",
                                                    name="notifications_mission_id_fkey"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_notifications_user_created", "notifications", ["user_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_notifications_user_created", table_name="notifications")
    op.drop_table("notifications")
    op.drop_index("ix_missions_scheduled_at", table_name="missions")
    for col in ("autostart", "status_reason", "repeat_until", "repeat", "scheduled_at"):
        op.drop_column("missions", col)
