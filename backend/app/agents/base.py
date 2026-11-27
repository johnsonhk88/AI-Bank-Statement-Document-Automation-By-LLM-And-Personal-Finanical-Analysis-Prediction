from abc import ABC, abstractmethod
from uuid import UUID

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    date: str = ""
    description: str = ""
    credit: float | None = None
    debit: float | None = None
    balance: float | None = None
    currency: str = "HKD"
    category: str = ""


class StatementFacts(BaseModel):
    bank_name: str = ""
    account_masked: str = ""
    currency: str = "HKD"
    period_start: str | None = None
    period_end: str | None = None
    opening_balance: float | None = None
    closing_balance: float | None = None
    tx_count: int = 0
    total_credits: float = 0.0
    total_debits: float = 0.0
    balance_ok: bool | None = None


class StageEvent(BaseModel):
    name: str
    status: str
    detail: str = ""


class AgentResult(BaseModel):
    markdown_report: str
    transactions: list[Transaction] = Field(default_factory=list)
    raw: dict | None = None
    statement: StatementFacts | None = None
    stages: list[StageEvent] = Field(default_factory=list)
    page_count: int | None = None
    qdrant_collection: str | None = None


class AgentInfo(BaseModel):
    name: str
    display_name: str
    enabled: bool
    description: str


class BaseAgentAdapter(ABC):
    name: str
    display_name: str
    enabled: bool = True
    description: str = ""

    @abstractmethod
    async def run(
        self,
        *,
        pdf_path: str,
        question: str,
        llm_provider_id: str,
        llm_model_id: str,
        agent_run_item_id: UUID,
    ) -> AgentResult: ...
