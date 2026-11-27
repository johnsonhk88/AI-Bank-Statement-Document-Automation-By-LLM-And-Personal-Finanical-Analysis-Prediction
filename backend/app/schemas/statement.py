import datetime
from uuid import UUID

from pydantic import BaseModel


class StatementOut(BaseModel):
    id: UUID
    document_id: UUID
    bank_name: str
    account_masked: str
    currency: str
    period_start: datetime.date | None = None
    period_end: datetime.date | None = None
    opening_balance: float | None = None
    closing_balance: float | None = None
    tx_count: int
    total_credits: float
    total_debits: float
    balance_ok: bool | None = None
    created_at: datetime.datetime
    model_config = {"from_attributes": True}


class StatementListResponse(BaseModel):
    items: list[StatementOut]
    total: int


class TransactionOut(BaseModel):
    id: UUID
    tx_date: datetime.date | None = None
    description: str
    debit: float | None = None
    credit: float | None = None
    balance: float | None = None
    currency: str
    category: str
    model_config = {"from_attributes": True}


class TransactionListResponse(BaseModel):
    items: list[TransactionOut]
    total: int
