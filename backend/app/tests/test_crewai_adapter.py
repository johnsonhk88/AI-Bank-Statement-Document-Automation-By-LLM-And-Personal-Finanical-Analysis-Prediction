import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.base import AgentResult, StageEvent, Transaction


class FakeCrewResult:
    def __init__(self, raw_text="crew report"):
        self.raw = raw_text

    def __str__(self):
        return self.raw


def _pipeline_result():
    return AgentResult(
        markdown_report="seed report",
        transactions=[Transaction(date="2024-01-02", description="Salary", credit=5000)],
        stages=[StageEvent(name="extract", status="succeeded")],
        page_count=1,
    )


@pytest.mark.asyncio
@patch("app.agents.crewai.adapter.run_pipeline", new_callable=AsyncMock)
@patch("app.agents.crewai.adapter.LLMProviderRegistry")
@patch("app.agents.crewai.adapter.Process")
@patch("app.agents.crewai.adapter.LLM")
@patch("app.agents.crewai.adapter.Task")
@patch("app.agents.crewai.adapter.Agent")
@patch("app.agents.crewai.adapter.Crew")
async def test_crewai_adapter_run_returns_agent_result(
    mock_crew, mock_agent, mock_task, mock_llm, mock_process, mock_registry_cls, mock_pipeline
):
    mock_pipeline.return_value = _pipeline_result()
    mock_registry = MagicMock()
    mock_registry.resolve = MagicMock(return_value=("openai/gpt-4o-mini", "https://api.openai.com/v1", "sk-test"))
    mock_registry_cls.return_value = mock_registry
    mock_crew_instance = MagicMock()
    mock_crew_instance.kickoff_async = AsyncMock(return_value=FakeCrewResult())
    mock_crew.return_value = mock_crew_instance

    from app.agents.crewai.adapter import CrewAIAdapter

    adapter = CrewAIAdapter()
    result = await adapter.run(
        pdf_path="/tmp/test.pdf",
        question="What is my balance?",
        llm_provider_id="openai",
        llm_model_id="openai/gpt-4o-mini",
        agent_run_item_id=uuid.uuid4(),
    )

    assert isinstance(result, AgentResult)
    assert result.markdown_report == "crew report"
    assert result.transactions[0].description == "Salary"
    mock_pipeline.assert_awaited()


@pytest.mark.asyncio
@patch("app.agents.crewai.adapter.run_pipeline", new_callable=AsyncMock)
@patch("app.agents.crewai.adapter.LLMProviderRegistry")
@patch("app.agents.crewai.adapter.Process")
@patch("app.agents.crewai.adapter.LLM")
@patch("app.agents.crewai.adapter.Task")
@patch("app.agents.crewai.adapter.Agent")
@patch("app.agents.crewai.adapter.Crew")
async def test_crewai_adapter_keeps_pipeline_when_crew_fails(
    mock_crew, mock_agent, mock_task, mock_llm, mock_process, mock_registry_cls, mock_pipeline
):
    mock_pipeline.return_value = _pipeline_result()
    mock_registry_cls.return_value.resolve = MagicMock(
        return_value=("openai/gpt-4o-mini", "https://api.openai.com/v1", "sk-test")
    )
    mock_crew.return_value.kickoff_async = AsyncMock(side_effect=RuntimeError("crew down"))

    from app.agents.crewai.adapter import CrewAIAdapter

    adapter = CrewAIAdapter()
    result = await adapter.run(
        pdf_path="/tmp/test.pdf",
        question="What is my balance?",
        llm_provider_id="openai",
        llm_model_id="openai/gpt-4o-mini",
        agent_run_item_id=uuid.uuid4(),
    )
    assert result.markdown_report == "seed report"
    assert result.transactions[0].credit == 5000
