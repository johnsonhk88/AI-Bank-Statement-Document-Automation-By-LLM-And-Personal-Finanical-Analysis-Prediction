from __future__ import annotations

from app.agents.base import StatementFacts, Transaction
from app.pipeline.report import render_report


async def refine_report_with_llm(
    *,
    facts: StatementFacts,
    transactions: list[Transaction],
    question: str,
    redacted_text: str,
    llm_model: str,
    base_url: str,
    api_key: str,
) -> str | None:
    if not question or not llm_model:
        return None
    try:
        from litellm import acompletion
    except Exception:
        return None

    base = render_report(facts, transactions, question)
    context = redacted_text[:8000]
    try:
        resp = await acompletion(
            model=llm_model,
            api_base=base_url or None,
            api_key=api_key or "none",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a personal finance analyst. Use only the extracted ledger "
                        "and redacted statement text. Do not invent numbers. Reply in Markdown."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{base}\n\n## Statement excerpt (redacted)\n{context}\n\nAnswer: {question}",
                },
            ],
            temperature=0.2,
            max_tokens=1500,
        )
    except Exception:
        return None
    choice = resp.choices[0].message
    content = getattr(choice, "content", None) or getattr(choice, "reasoning_content", None)
    if not content:
        return None
    return str(content)
