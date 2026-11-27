from __future__ import annotations

from decimal import Decimal, InvalidOperation
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import AgentResult, StatementFacts
from app.core.hashing import tx_fingerprint
from app.models.document import Document
from app.models.agent_run import AgentRunItem
from app.models.statement import Statement, StatementTxn
from app.services.analytics import parse_tx_date


def _dec(value) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(round(float(value), 2)))
    except (TypeError, ValueError, InvalidOperation):
        return None


def _dec0(value) -> Decimal:
    return _dec(value) or Decimal("0.00")


async def persist_ledger(
    db: AsyncSession,
    item: AgentRunItem,
    doc: Document,
    result: AgentResult,
) -> None:
    facts = result.statement or StatementFacts()
    owner_id: UUID = doc.owner_id

    existing = await db.execute(select(Statement).where(Statement.document_id == doc.id, Statement.deleted_at.is_(None)))
    stmt = existing.scalar_one_or_none()
    if stmt is None:
        stmt = Statement(document_id=doc.id, owner_id=owner_id)
        db.add(stmt)
        await db.flush()

    stmt.bank_name = facts.bank_name or stmt.bank_name
    stmt.account_masked = facts.account_masked or stmt.account_masked
    stmt.currency = facts.currency or "HKD"
    stmt.period_start = parse_tx_date(facts.period_start)
    stmt.period_end = parse_tx_date(facts.period_end)
    stmt.opening_balance = _dec(facts.opening_balance)
    stmt.closing_balance = _dec(facts.closing_balance)
    stmt.tx_count = facts.tx_count
    stmt.total_credits = _dec0(facts.total_credits)
    stmt.total_debits = _dec0(facts.total_debits)
    stmt.balance_ok = facts.balance_ok
    stmt.source_item_id = item.id

    seen: set[str] = set()
    for tx in result.transactions:
        fp = tx_fingerprint(tx.date, tx.description, tx.credit, tx.debit)
        if fp in seen:
            continue
        seen.add(fp)
        found = await db.execute(
            select(StatementTxn).where(
                StatementTxn.statement_id == stmt.id,
                StatementTxn.fingerprint == fp,
            )
        )
        row = found.scalar_one_or_none()
        if row is None:
            row = StatementTxn(
                statement_id=stmt.id,
                document_id=doc.id,
                owner_id=owner_id,
                fingerprint=fp,
            )
            db.add(row)
        row.tx_date = parse_tx_date(tx.date)
        row.description = (tx.description or "")[:1024]
        row.debit = _dec(tx.debit)
        row.credit = _dec(tx.credit)
        row.balance = _dec(tx.balance)
        row.currency = tx.currency or "HKD"
        row.category = (tx.category or "")[:64]
        row.deleted_at = None

    if result.page_count:
        doc.page_count = result.page_count
    if result.qdrant_collection:
        doc.qdrant_collection = result.qdrant_collection

    item.statement_id = stmt.id
    item.stages = [s.model_dump() for s in result.stages]
    item.tx_count = len(result.transactions)
    item.total_credits = _dec0(facts.total_credits)
    item.total_debits = _dec0(facts.total_debits)
    item.markdown_report = result.markdown_report
    item.transactions = [t.model_dump() for t in result.transactions]
