from __future__ import annotations

from app.agents.base import Transaction

_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Income", ("salary", "payroll", "wages", "bonus", "dividend", "interest received")),
    ("Housing", ("rent", "mortgage", "rates", "management fee", "landlord")),
    ("Transport", ("mtr", "taxi", "uber", "bus", "minibus", "octopus", "parking", "petrol", "shell", "caltex")),
    ("Groceries", ("wellcome", "park n shop", "parknshop", "7-eleven", "7 eleven", "supermarket", "marketplace")),
    ("Dining", ("restaurant", "cafe", "mcdonald", "starbucks", "kfc", "food")),
    ("Utilities", ("clp", "hkelectric", "towngas", "water supplies", "hkbn", "pccw", "smartone", "csl")),
    ("Subscriptions", ("netflix", "spotify", "youtube", "icloud", "google one", "microsoft 365")),
    ("Transfers", ("fps", "payme", "alipay", "wechat pay", "transfer", "chats")),
    ("Cash", ("atm", "withdrawal", "cash")),
    ("Fees", ("fee", "charge", "commission")),
]


def categorize_one(description: str) -> str:
    blob = description.lower()
    for category, needles in _RULES:
        if any(n in blob for n in needles):
            return category
    return "Uncategorized"


def categorize(transactions: list[Transaction]) -> list[Transaction]:
    out = []
    for t in transactions:
        cat = t.category or categorize_one(t.description)
        out.append(t.model_copy(update={"category": cat}))
    return out
