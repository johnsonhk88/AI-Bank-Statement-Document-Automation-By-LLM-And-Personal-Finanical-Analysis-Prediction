from __future__ import annotations

from pathlib import Path
from uuid import UUID

from app.agents.base import AgentResult, StageEvent
from app.agents.llm_provider import LLMProviderRegistry
from app.config import settings
from app.pipeline.analyze import refine_report_with_llm
from app.pipeline.categorize import categorize
from app.pipeline.extract import extract_pdf, is_sparse
from app.pipeline.layout import ocr_with_layout
from app.pipeline.parse import parse_transactions_heuristic, parse_transactions_llm
from app.pipeline.redact import redact_pii
from app.pipeline.report import render_report
from app.pipeline.verify import verify_and_facts


def _resolve_llm(provider_id: str, model_id: str) -> tuple[str, str, str] | None:
    if not provider_id or not model_id:
        return None
    try:
        return LLMProviderRegistry().resolve(provider_id, model_id)
    except Exception:
        return None


async def run_pipeline(
    *,
    pdf_path: str | Path,
    question: str,
    llm_provider_id: str = "",
    llm_model_id: str = "",
    collection_name: str | None = None,
    agent_run_item_id: UUID | None = None,
    enable_ocr: bool | None = None,
) -> AgentResult:
    stages: list[StageEvent] = []
    enable_ocr = settings.ENABLE_OCR if enable_ocr is None else enable_ocr
    llm = _resolve_llm(llm_provider_id, llm_model_id)

    text, page_count = extract_pdf(pdf_path)
    stages.append(
        StageEvent(name="extract", status="succeeded", detail=f"{page_count} pages, {len(text)} chars")
    )

    if is_sparse(text, page_count) and enable_ocr:
        ocr_text = ocr_with_layout(pdf_path)
        if ocr_text.strip():
            text = ocr_text
            stages.append(StageEvent(name="ocr", status="succeeded", detail=f"{len(ocr_text)} chars"))
        else:
            stages.append(StageEvent(name="ocr", status="skipped", detail="OCR extras or weights unavailable"))
    else:
        stages.append(StageEvent(name="ocr", status="skipped", detail="native text sufficient"))

    if not text.strip():
        raise ValueError("No text could be extracted from the PDF")

    redacted = redact_pii(text)
    stages.append(StageEvent(name="redact", status="succeeded"))

    txs = parse_transactions_heuristic(redacted)
    parse_detail = f"heuristic {len(txs)} rows"
    facts = verify_and_facts(txs, redacted)
    if (not txs or facts.balance_ok is False) and llm:
        try:
            llm_txs = await parse_transactions_llm(redacted, llm[0], llm[1], llm[2])
            if llm_txs:
                txs = llm_txs
                parse_detail = f"llm {len(txs)} rows"
                facts = verify_and_facts(txs, redacted)
        except Exception as exc:
            parse_detail += f"; llm fallback failed: {exc}"[:180]
    stages.append(StageEvent(name="parse", status="succeeded" if txs else "failed", detail=parse_detail))

    txs = categorize(txs)
    stages.append(StageEvent(name="categorize", status="succeeded"))

    facts = verify_and_facts(txs, redacted)
    stages.append(
        StageEvent(
            name="verify",
            status="succeeded" if facts.balance_ok is not False else "failed",
            detail=f"opening={facts.opening_balance} closing={facts.closing_balance} ok={facts.balance_ok}",
        )
    )

    collection = collection_name or (f"doc_{agent_run_item_id}" if agent_run_item_id else "statements")
    try:
        from app.agents.crewai.rag import store_in_qdrant

        store_in_qdrant(redacted, collection)
        stages.append(StageEvent(name="store", status="succeeded", detail=collection))
    except Exception as exc:
        collection = None
        stages.append(StageEvent(name="store", status="skipped", detail=str(exc)[:200]))

    report = render_report(facts, txs, question)
    if llm and question:
        refined = await refine_report_with_llm(
            facts=facts,
            transactions=txs,
            question=question,
            redacted_text=redacted,
            llm_model=llm[0],
            base_url=llm[1],
            api_key=llm[2],
        )
        if refined:
            report = refined
            stages.append(StageEvent(name="report", status="succeeded", detail="llm"))
        else:
            stages.append(StageEvent(name="report", status="succeeded", detail="template"))
    else:
        stages.append(StageEvent(name="report", status="succeeded", detail="template"))

    return AgentResult(
        markdown_report=report,
        transactions=txs,
        statement=facts,
        stages=stages,
        page_count=page_count,
        qdrant_collection=collection,
        raw={"redacted_chars": len(redacted)},
    )
