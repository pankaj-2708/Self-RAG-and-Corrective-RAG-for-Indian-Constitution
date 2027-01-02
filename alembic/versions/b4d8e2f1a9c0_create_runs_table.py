"""create runs table

Revision ID: b4d8e2f1a9c0
Revises: 092f9773c3d3
Create Date: 2027-01-02 15:08:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b4d8e2f1a9c0"
down_revision: Union[str, Sequence[str], None] = "092f9773c3d3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "runs",
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("thread_id", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'quota_exceeded')",
            name="ck_runs_status",
        ),
        sa.ForeignKeyConstraint(["thread_id"], ["threads.thread_id"]),
        sa.ForeignKeyConstraint(["user_id"], ["user.user_id"]),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index(
        "ix_runs_user_id_status", "runs", ["user_id", "status"], unique=False
    )
    op.create_index(
        "uq_runs_thread_id_running",
        "runs",
        ["thread_id"],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("uq_runs_thread_id_running", table_name="runs")
    op.drop_index("ix_runs_user_id_status", table_name="runs")
    op.drop_table("runs")
