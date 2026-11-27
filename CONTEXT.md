# BankAI

Personal bank-statement automation: upload PDFs, extract a ledger, answer questions, keep history.

## Language

**Statement document**:
The uploaded PDF file (bytes in object storage, metadata in Postgres). Identified by content hash.
_Avoid_: attachment, blob, file

**Statement**:
The parsed financial period for one statement document: bank, masked account, dates, opening/closing balances.
_Avoid_: report, document, PDF

**Transaction**:
One ledger line: date, description, debit, credit, running balance, currency, category.
_Avoid_: entry, record, row, posting

**Analysis run**:
One batch job: N statement documents, one shared question, one chosen agent harness and LLM.
_Avoid_: job, batch, crew (the harness is not the run)

**Analysis item**:
The per-document child of an analysis run: stage log, markdown report, snapshot totals.
_Avoid_: task, celery job

**Pipeline**:
The ordered stages that turn a PDF into a statement and transactions (extract, OCR, redact, parse, verify, categorize, store, report). Shared by every harness.
_Avoid_: workflow, crew, agent

**Agent harness**:
How analysis/report is produced after (or around) the pipeline: deterministic pipeline, CrewAI, or Deep Agents.
_Avoid_: model, LLM, skill

**Ledger**:
Canonical `statements` + `transactions` rows in Postgres. Source of truth for history and totals.
_Avoid_: JSON blob, Qdrant, report

**Object store**:
S3-compatible bucket (RustFS locally) that holds PDF bytes. Not the ledger.
_Avoid_: disk, volume, uploads folder
