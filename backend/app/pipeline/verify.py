from __future__ import annotations

from app.agents.base import StatementFacts, Transaction
from app.services.analytics import parse_tx_date


def _n(v: float | None) -> float:
    return float(v) if v is not None else 0.0


def verify_and_facts(transactions: list[Transaction], text: str = "") -> StatementFacts:
    credits = round(sum(_n(t.credit) for t in transactions), 2)
    debits = round(sum(_n(t.debit) for t in transactions), 2)
    dates = [parse_tx_date(t.date) for t in transactions]
    dated = [d for d in dates if d is not None]
    opening = None
    closing = None
    for t in transactions:
        if t.description.lower().startswith("opening") and t.balance is not None:
            opening = t.balance
            break
    if opening is None:
        for t in transactions:
            if t.balance is not None:
                opening = round(t.balance - _n(t.credit) + _n(t.debit), 2)
                break
    for t in reversed(transactions):
        if t.balance is not None:
            closing = t.balance
            break
    balance_ok = None
    if opening is not None and closing is not None:
        expected = round(opening + credits - debits, 2)
        balance_ok = abs(expected - closing) < 0.05

    bank = ""
    lowered = text.lower()
    for name in ("hsbc", "hang seng", "boc", "bank of china", "standard chartered", "citibank", "dbs"):
        if name in lowered:
            bank = name.title()
            break

    return StatementFacts(
        bank_name=bank,
        currency=next((t.currency for t in transactions if t.currency), "HKD"),
        period_start=min(dated).isoformat() if dated else None,
        period_end=max(dated).isoformat() if dated else None,
        opening_balance=opening,
        closing_balance=closing,
        tx_count=len(transactions),
        total_credits=credits,
        total_debits=debits,
        balance_ok=balance_ok,
    )
