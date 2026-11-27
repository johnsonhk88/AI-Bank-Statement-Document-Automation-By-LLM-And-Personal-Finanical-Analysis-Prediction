# BankAI backend

FastAPI service for bank statement document automation. HTTP routes stay under `/api/*`.

See [getting started](../docs/guides/getting-started.md) and the [spec](../docs/specs/2026-07-25-full-stack-app-design.md).

PDFs live in RustFS/S3. Statements, transactions, and analysis history live in Postgres. Choose **pipeline**, **CrewAI**, or **Deep Agents** per run.
