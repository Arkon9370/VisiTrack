"""Employee IDs, so two people can share a name."""

import sqlalchemy as sa
from alembic import op

revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("employee_id", sa.String(), nullable=True))
        batch_op.drop_index(batch_op.f("ix_users_slug"))
        batch_op.create_index(batch_op.f("ix_users_slug"), ["slug"], unique=False)
        batch_op.create_index(batch_op.f("ix_users_employee_id"), ["employee_id"], unique=True)


def downgrade() -> None:
    # Fails if people sharing a name were enrolled after the upgrade. Rename them first.
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_users_employee_id"))
        batch_op.drop_index(batch_op.f("ix_users_slug"))
        batch_op.create_index(batch_op.f("ix_users_slug"), ["slug"], unique=True)
        batch_op.drop_column("employee_id")
