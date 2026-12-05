"""Energy calibration samples: predicted vs measured Wh per finished mission (drives the model correction factor).

Revision ID: 0005_energy_calibration
Revises: 0004_scheduling
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005_energy_calibration"
down_revision = "0004_scheduling"
branch_labels = None
depends_on = None

UUID = postgresql.UUID(as_uuid=True)


def upgrade() -> None:
    op.create_table(
        "energy_calibrations",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("model_id", sa.Integer(), sa.ForeignKey("drone_models.id", ondelete="CASCADE",
                                                          name="energy_calibrations_model_id_fkey"), nullable=False),
        sa.Column("mission_id", UUID, sa.ForeignKey("missions.id", ondelete="SET NULL",
                                                    name="energy_calibrations_mission_id_fkey"), nullable=True),
        sa.Column("drone_id", sa.String(64), nullable=False),
        sa.Column("predicted_wh", sa.Float(), nullable=False),
        sa.Column("measured_wh", sa.Float(), nullable=False),
        sa.Column("ratio", sa.Float(), nullable=False),
        sa.Column("start_v", sa.Float(), nullable=False),
        sa.Column("end_v", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_energy_calibrations_model_created", "energy_calibrations", ["model_id", "created_at"])
    op.create_index("ix_energy_calibrations_mission", "energy_calibrations", ["mission_id"], unique=True)


def downgrade() -> None:
    op.drop_table("energy_calibrations")
