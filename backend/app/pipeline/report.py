from __future__ import annotations

from app.agents.base import StatementFacts, Transaction


def render_report(facts: StatementFacts, transactions: list[Transaction], question: str) -> str:
    ok = "yes" if facts.balance_ok else "no" if facts.balance_ok is False else "n/a"
    opening = facts.opening_balance if facts.opening_balance is not None else 0
    closing = facts.closing_balance if facts.closing_balance is not None else 0
    lines = [
        "# Bank statement analysis",
        "",
        f"- Bank: **{facts.bank_name or 'Unknown'}**",
        f"- Period: **{facts.period_start or '?'}** → **{facts.period_end or '?'}**",
        f"- Currency: **{facts.currency}**",
        f"- Opening balance: **{opening:,.2f}**",
        f"- Closing balance: **{closing:,.2f}**",
        f"- Total credits: **{facts.total_credits:,.2f}**",
        f"- Total debits: **{facts.total_debits:,.2f}**",
        f"- Transactions: **{facts.tx_count}**",
        f"- Identity check (opening + credits − debits = closing): **{ok}**",
        "",
        f"## Question",
        question or "(none)",
        "",
        "## Transactions",
        "",
        "| Date | Description | Category | Credit | Debit | Balance |",
        "|---|---|---|---:|---:|---:|",
    ]
    for t in transactions[:200]:
        lines.append(
            f"| {t.date} | {t.description.replace('|', '/')} | {t.category or ''} | "
            f"{'' if t.credit is None else f'{t.credit:,.2f}'} | "
            f"{'' if t.debit is None else f'{t.debit:,.2f}'} | "
            f"{'' if t.balance is None else f'{t.balance:,.2f}'} |"
        )
    if not transactions:
        lines.append("|  | _none extracted_ |  |  |  |  |")
    lines.append("")
    return "\n".join(lines)
