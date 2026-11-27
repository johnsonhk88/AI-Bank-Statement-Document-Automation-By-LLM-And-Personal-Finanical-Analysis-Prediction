"""statements + transactions ledger; analysis item snapshots

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-27
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "statements",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("bank_name", sa.String(255), nullable=False, server_default=""),
        sa.Column("account_masked", sa.String(64), nullable=False, server_default=""),
        sa.Column("currency", sa.String(8), nullable=False, server_default="HKD"),
        sa.Column("period_start", sa.Date(), nullable=True),
        sa.Column("period_end", sa.Date(), nullable=True),
        sa.Column("opening_balance", sa.Numeric(14, 2), nullable=True),
        sa.Column("closing_balance", sa.Numeric(14, 2), nullable=True),
        sa.Column("tx_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_credits", sa.Numeric(14, 2), nullable=False, server_default="0"),
        sa.Column("total_debits", sa.Numeric(14, 2), nullable=False, server_default="0"),
        sa.Column("balance_ok", sa.Boolean(), nullable=True),
        sa.Column("source_item_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_statements_owner", "statements", ["owner_id"])
    op.create_unique_constraint("uq_statements_document_id", "statements", ["document_id"])

    op.create_table(
        "transactions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column(
            "statement_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("statements.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("tx_date", sa.Date(), nullable=True),
        sa.Column("description", sa.String(1024), nullable=False, server_default=""),
        sa.Column("debit", sa.Numeric(14, 2), nullable=True),
        sa.Column("credit", sa.Numeric(14, 2), nullable=True),
        sa.Column("balance", sa.Numeric(14, 2), nullable=True),
        sa.Column("currency", sa.String(8), nullable=False, server_default="HKD"),
        sa.Column("category", sa.String(64), nullable=False, server_default=""),
        sa.Column("fingerprint", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_transactions_owner_date", "transactions", ["owner_id", "tx_date"])
    op.create_index("ix_transactions_statement", "transactions", ["statement_id"])
    op.create_index("ix_transactions_category", "transactions", ["category"])
    op.create_unique_constraint("uq_transactions_statement_fingerprint", "transactions", ["statement_id", "fingerprint"])

    op.add_column("agent_run_items", sa.Column("stages", postgresql.JSONB(), nullable=True))
    op.add_column(
        "agent_run_items",
        sa.Column("statement_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("statements.id"), nullable=True),
    )
    op.add_column("agent_run_items", sa.Column("tx_count", sa.Integer(), nullable=True))
    op.add_column("agent_run_items", sa.Column("total_credits", sa.Numeric(14, 2), nullable=True))
    op.add_column("agent_run_items", sa.Column("total_debits", sa.Numeric(14, 2), nullable=True))


def downgrade() -> None:
    op.drop_column("agent_run_items", "total_debits")
    op.drop_column("agent_run_items", "total_credits")
    op.drop_column("agent_run_items", "tx_count")
    op.drop_column("agent_run_items", "statement_id")
    op.drop_column("agent_run_items", "stages")
    op.drop_table("transactions")
    op.drop_table("statements")
