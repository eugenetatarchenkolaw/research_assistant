import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("question", sa.String, nullable=False),
        sa.Column("found", sa.Boolean, nullable=False),
        sa.Column("best_chunk", sa.String),
        sa.Column("best_score", sa.Float),
        sa.Column("elapsed_ms", sa.Float, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("predictions")
