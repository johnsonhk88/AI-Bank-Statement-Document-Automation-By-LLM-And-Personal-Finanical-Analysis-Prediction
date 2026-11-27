from __future__ import annotations

import datetime
import uuid
from decimal import Decimal

from sqlalchemy import Boolean, Date, ForeignKey, Integer, Numeric, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.mixins import SoftDeleteMixin, TimestampMixin


class Statement(Base, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "statements"

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id"), unique=True, nullable=False
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    bank_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    account_masked: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    currency: Mapped[str] = mapped_column(String(8), default="HKD", nullable=False)
    period_start: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    period_end: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    opening_balance: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    closing_balance: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    tx_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_credits: Mapped[Decimal] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    total_debits: Mapped[Decimal] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    balance_ok: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    source_item_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    transactions: Mapped[list["StatementTxn"]] = relationship(
        "StatementTxn", back_populates="statement", cascade="all, delete-orphan"
    )


class StatementTxn(Base, TimestampMixin, SoftDeleteMixin):
    __tablename__ = "transactions"
    __table_args__ = (UniqueConstraint("statement_id", "fingerprint", name="uq_transactions_statement_fingerprint"),)

    statement_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("statements.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("documents.id"), nullable=False)
    owner_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    tx_date: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    description: Mapped[str] = mapped_column(String(1024), default="", nullable=False)
    debit: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    credit: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    balance: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    currency: Mapped[str] = mapped_column(String(8), default="HKD", nullable=False)
    category: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(32), nullable=False)
    statement: Mapped[Statement] = relationship("Statement", back_populates="transactions")
