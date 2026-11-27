from __future__ import annotations

import re

from app.agents.base import Transaction

_DATE = re.compile(
    r"\b("
    r"\d{4}-\d{1,2}-\d{1,2}"
    r"|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|"
    r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}"
    r")\b"
)
_AMOUNT = re.compile(r"(?<![\w.])(-?\d{1,3}(?:,\d{3})*(?:\.\d{2})|-?\d+\.\d{2})(?![\d.])")
_OPENING = re.compile(r"(?i)(opening balance|balance brought forward|b/f|brought forward)")
_CLOSING = re.compile(r"(?i)(closing balance|balance carried forward|c/f|carried forward)")


def _num(raw: str) -> float:
    return float(raw.replace(",", ""))


def parse_transactions_heuristic(text: str, currency: str = "HKD") -> list[Transaction]:
    rows: list[Transaction] = []
    prev_balance: float | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        dm = _DATE.search(line)
        if not dm:
            continue
        amounts = [_num(a) for a in _AMOUNT.findall(line)]
        if not amounts:
            continue
        desc = line
        desc = _DATE.sub("", desc)
        for a in _AMOUNT.findall(line):
            desc = desc.replace(a, "", 1)
        desc = re.sub(r"\s+", " ", desc).strip(" |-") or "Transaction"

        credit = debit = balance = None
        if _OPENING.search(line):
            balance = amounts[-1]
            prev_balance = balance
            desc = "Opening balance"
        elif _CLOSING.search(line) and len(amounts) == 1:
            balance = amounts[0]
            prev_balance = balance
            desc = "Closing balance"
        elif len(amounts) >= 3:
            debit, credit, balance = amounts[0], amounts[1], amounts[2]
            if debit == 0:
                debit = None
            if credit == 0:
                credit = None
            prev_balance = balance
        elif len(amounts) == 2:
            movement, balance = amounts[0], amounts[1]
            if prev_balance is not None:
                if balance > prev_balance + 0.005:
                    credit = abs(movement)
                elif balance < prev_balance - 0.005:
                    debit = abs(movement)
                else:
                    credit = abs(movement) if movement > 0 else None
                    debit = abs(movement) if movement < 0 else None
            else:
                credit = movement if movement > 0 else None
                debit = abs(movement) if movement < 0 else None
            prev_balance = balance
        else:
            value = amounts[0]
            if prev_balance is not None:
                balance = value
                delta = value - prev_balance
                if delta > 0.005:
                    credit = delta
                elif delta < -0.005:
                    debit = abs(delta)
                prev_balance = value
            else:
                if _OPENING.search(line):
                    balance = value
                    prev_balance = value
                else:
                    credit = value if value > 0 else None
                    debit = abs(value) if value < 0 else None

        rows.append(
            Transaction(
                date=dm.group(1),
                description=desc[:512],
                credit=credit,
                debit=debit,
                balance=balance,
                currency=currency,
            )
        )
    return rows


async def parse_transactions_llm(
    text: str,
    llm_model: str,
    base_url: str,
    api_key: str,
) -> list[Transaction]:
    import instructor
    from litellm import acompletion
    from pydantic import BaseModel

    class ExtractionResult(BaseModel):
        transactions: list[Transaction]

    client = instructor.from_litellm(acompletion)
    resp = await client.chat.completions.create(
        model=llm_model,
        api_base=base_url or None,
        api_key=api_key,
        response_model=ExtractionResult,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract all financial transactions. Fields: date, description, credit, "
                    "debit, balance, currency (default HKD), category. "
                    "Balance-change rule: higher balance = Credit, lower = Debit."
                ),
            },
            {"role": "user", "content": text[:24000]},
        ],
        temperature=0,
    )
    return resp.transactions
