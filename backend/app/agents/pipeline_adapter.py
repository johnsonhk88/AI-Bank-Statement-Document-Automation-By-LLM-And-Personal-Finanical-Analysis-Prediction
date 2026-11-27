from uuid import UUID

from app.agents.base import AgentResult, BaseAgentAdapter
from app.pipeline.run import run_pipeline


class PipelineAdapter(BaseAgentAdapter):
    name = "pipeline"
    display_name = "Pipeline (deterministic)"
    enabled = True
    description = "Extract, redact, parse, verify, and report without an agent loop"

    async def run(
        self,
        *,
        pdf_path: str,
        question: str,
        llm_provider_id: str,
        llm_model_id: str,
        agent_run_item_id: UUID,
    ) -> AgentResult:
        return await run_pipeline(
            pdf_path=pdf_path,
            question=question,
            llm_provider_id=llm_provider_id,
            llm_model_id=llm_model_id,
            collection_name=f"doc_{agent_run_item_id}",
            agent_run_item_id=agent_run_item_id,
        )
