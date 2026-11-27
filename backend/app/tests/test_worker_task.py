import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.base import AgentResult, Transaction


def _mock_scalar_result(value):
    r = MagicMock()
    r.scalar_one_or_none.return_value = value
    return r


def _mock_scalars_result(values):
    r = MagicMock()
    r.scalars.return_value.all.return_value = values
    return r


def _build_mocks():
    item_id = uuid.uuid4()
    run_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    mock_item = MagicMock()
    mock_item.id = item_id
    mock_item.run_id = run_id
    mock_item.document_id = doc_id
    mock_item.status = "pending"
    mock_item.error = None
    mock_item.markdown_report = None
    mock_item.transactions = None
    mock_item.started_at = None
    mock_item.finished_at = None

    mock_run = MagicMock()
    mock_run.id = run_id
    mock_run.agent = "pipeline"
    mock_run.question = "test question"
    mock_run.llm_provider = "openai"
    mock_run.llm_model = "openai/gpt-4o-mini"
    mock_run.status = "pending"
    mock_run.started_at = None
    mock_run.finished_at = None

    mock_doc = MagicMock()
    mock_doc.storage_path = "documents/abc.pdf"

    mock_adapter = AsyncMock()
    mock_adapter.run.return_value = AgentResult(
        markdown_report="## Test Report",
        transactions=[
            Transaction(date="2026-01-01", description="Coffee", debit=45.00),
            Transaction(date="2026-01-02", description="Salary", credit=5000.00),
        ],
    )

    return item_id, mock_item, mock_run, mock_doc, mock_adapter


def _mock_store():
    mock_store = MagicMock()
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = "/tmp/test.pdf"
    mock_cm.__exit__.return_value = False
    mock_store.as_local_path.return_value = mock_cm
    return mock_store


def _make_session_mock(*execute_results):
    mock_session = MagicMock()
    mock_session.execute = AsyncMock(side_effect=list(execute_results))
    mock_session.commit = AsyncMock()
    return mock_session


def _store():
    cm = MagicMock()
    cm.__enter__.return_value = "/tmp/test.pdf"
    cm.__exit__.return_value = False
    store = MagicMock()
    store.open_temp.return_value = cm
    return store


def _patches():
    return (
        patch("app.worker.runner.persist_ledger", new_callable=AsyncMock),
        patch("app.worker.runner.get_store", return_value=_store()),
        patch("app.worker.runner.agent_registry"),
        patch("app.worker.runner.AsyncSessionLocal"),
    )


def test_run_item_sets_status_succeeded():
    item_id, mock_item, mock_run, mock_doc, mock_adapter = _build_mocks()
    with _patches()[0], _patches()[1], patch("app.worker.runner.agent_registry") as mock_registry, patch(
        "app.worker.runner.AsyncSessionLocal"
    ) as mock_session_cls, patch("app.worker.runner.persist_ledger", new_callable=AsyncMock), patch(
        "app.worker.runner.get_store", return_value=_store()
    ):
        mock_registry.get.return_value = mock_adapter
        mock_session = _make_session_mock(
            _mock_scalar_result(mock_item),
            _mock_scalar_result(mock_run),
            _mock_scalar_result(mock_doc),
            _mock_scalar_result(mock_run),
            _mock_scalars_result([mock_item]),
        )
        mock_session_cls.return_value.__aenter__.return_value = mock_session

        from app.worker.celery_app import celery_app

        celery_app.conf.task_always_eager = True
        from app.worker.tasks import run_agent_item

        run_agent_item(str(item_id))

        assert mock_item.status == "succeeded"
        assert mock_item.markdown_report == "## Test Report"
        assert len(mock_item.transactions) == 2
        assert mock_item.error is None
        assert mock_run.status == "succeeded"


def test_run_item_sets_status_failed_on_exception():
    item_id, mock_item, mock_run, mock_doc, _ = _build_mocks()
    mock_adapter = AsyncMock()
    mock_adapter.run.side_effect = RuntimeError("LLM inference timeout after 60s")

    with patch("app.worker.runner.persist_ledger", new_callable=AsyncMock), patch(
        "app.worker.runner.get_store", return_value=_store()
    ), patch("app.worker.runner.agent_registry") as mock_registry, patch(
        "app.worker.runner.AsyncSessionLocal"
    ) as mock_session_cls:
        mock_registry.get.return_value = mock_adapter
        mock_session = _make_session_mock(
            _mock_scalar_result(mock_item),
            _mock_scalar_result(mock_run),
            _mock_scalar_result(mock_doc),
            _mock_scalar_result(mock_run),
            _mock_scalars_result([mock_item]),
        )
        mock_session_cls.return_value.__aenter__.return_value = mock_session

        from app.worker.celery_app import celery_app

        celery_app.conf.task_always_eager = True
        from app.worker.tasks import run_agent_item

        run_agent_item(str(item_id))

        assert mock_item.status == "failed"
        assert "LLM inference timeout" in mock_item.error
        assert mock_item.markdown_report is None
        assert mock_run.status == "failed"


def test_refresh_run_status_partial_when_mixed():
    item_id, mock_item, mock_run, mock_doc, mock_adapter = _build_mocks()
    second_item = MagicMock()
    second_item.status = "failed"

    with patch("app.worker.runner.persist_ledger", new_callable=AsyncMock), patch(
        "app.worker.runner.get_store", return_value=_store()
    ), patch("app.worker.runner.agent_registry") as mock_registry, patch(
        "app.worker.runner.AsyncSessionLocal"
    ) as mock_session_cls:
        mock_registry.get.return_value = mock_adapter
        mock_session = _make_session_mock(
            _mock_scalar_result(mock_item),
            _mock_scalar_result(mock_run),
            _mock_scalar_result(mock_doc),
            _mock_scalar_result(mock_run),
            _mock_scalars_result([mock_item, second_item]),
        )
        mock_session_cls.return_value.__aenter__.return_value = mock_session

        from app.worker.celery_app import celery_app

        celery_app.conf.task_always_eager = True
        from app.worker.tasks import run_agent_item

        run_agent_item(str(item_id))
        assert mock_item.status == "succeeded"
        assert mock_run.status == "partial"


def test_run_item_raises_on_missing_item():
    missing_id = uuid.uuid4()
    with patch("app.worker.runner.AsyncSessionLocal") as mock_session_cls:
        mock_session = _make_session_mock(_mock_scalar_result(None))
        mock_session_cls.return_value.__aenter__.return_value = mock_session
        from app.worker.celery_app import celery_app

        celery_app.conf.task_always_eager = True
        from app.worker.tasks import run_agent_item

        with pytest.raises(Exception):
            run_agent_item(str(missing_id))
