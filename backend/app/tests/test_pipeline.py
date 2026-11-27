import pytest

from app.agents.base import Transaction
from app.pipeline.categorize import categorize
from app.pipeline.extract import is_sparse
from app.pipeline.parse import parse_transactions_heuristic
from app.pipeline.redact import redact_pii
from app.pipeline.report import render_report
from app.pipeline.verify import verify_and_facts

SAMPLE = """
HSBC Hong Kong
01/01/2024 Opening balance                         1,000.00
02/01/2024 Salary                         5,000.00 6,000.00
03/01/2024 Rent               2,000.00             4,000.00
04/01/2024 Closing balance                         4,000.00
"""


def test_redact_email_phone_account():
    raw = "Email me at jane@bank.hk or 555-123-4567 account 123456789012"
    out = redact_pii(raw)
    assert "jane@bank.hk" not in out
    assert "555-123-4567" not in out
    assert "123456789012" not in out
    assert "[REDACTED_EMAIL]" in out
    assert "[REDACTED_ACCOUNT]" in out


def test_heuristic_parse_and_verify():
    txs = parse_transactions_heuristic(SAMPLE)
    assert len(txs) >= 3
    facts = verify_and_facts(txs, SAMPLE)
    assert facts.total_credits >= 5000
    assert facts.total_debits >= 2000
    assert facts.tx_count == len(txs)


def test_categorize_salary_and_rent():
    txs = categorize(
        [
            Transaction(date="2024-01-02", description="Salary", credit=5000),
            Transaction(date="2024-01-03", description="Rent payment", debit=2000),
        ]
    )
    assert txs[0].category == "Income"
    assert txs[1].category == "Housing"


def test_report_contains_totals():
    txs = parse_transactions_heuristic(SAMPLE)
    facts = verify_and_facts(txs, SAMPLE)
    md = render_report(facts, txs, "What is my closing balance?")
    assert "Bank statement analysis" in md
    assert "closing" in md.lower()


def test_is_sparse():
    assert is_sparse("hi", 1)
    assert not is_sparse("x" * 500, 1)


def test_extract_pdf_page_count(tmp_path):
    fitz = pytest.importorskip("fitz")
    from app.pipeline.extract import extract_pdf

    path = tmp_path / "stmt.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), SAMPLE)
    doc.save(path)
    doc.close()
    text, pages = extract_pdf(path)
    assert pages == 1
    assert "Salary" in text


@pytest.mark.asyncio
async def test_pipeline_adapter_on_synthetic_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    from uuid import uuid4

    from app.agents.pipeline_adapter import PipelineAdapter

    path = tmp_path / "stmt.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), SAMPLE)
    doc.save(path)
    doc.close()

    adapter = PipelineAdapter()
    result = await adapter.run(
        pdf_path=str(path),
        question="Summarise this statement",
        llm_provider_id="",
        llm_model_id="",
        agent_run_item_id=uuid4(),
    )
    assert result.markdown_report
    assert result.page_count == 1
    assert any(s.name == "extract" for s in result.stages)
