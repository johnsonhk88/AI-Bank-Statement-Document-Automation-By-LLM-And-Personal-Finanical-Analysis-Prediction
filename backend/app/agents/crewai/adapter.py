from uuid import UUID

from crewai import Agent, Crew, LLM, Process, Task

from app.agents.base import AgentResult, BaseAgentAdapter, StageEvent
from app.agents.llm_provider import LLMProviderRegistry
from app.pipeline.extract import extract_pdf
from app.pipeline.redact import redact_pii
from app.pipeline.run import run_pipeline


class CrewAIAdapter(BaseAgentAdapter):
    name = "crewai"
    display_name = "CrewAI (multi-agent)"
    enabled = True
    description = "Shared pipeline plus CrewAI agents for analysis and report"

    def __init__(self):
        self._llm_registry = LLMProviderRegistry()

    async def run(
        self,
        *,
        pdf_path: str,
        question: str,
        llm_provider_id: str,
        llm_model_id: str,
        agent_run_item_id: UUID,
    ) -> AgentResult:
        result = await run_pipeline(
            pdf_path=pdf_path,
            question=question,
            llm_provider_id=llm_provider_id,
            llm_model_id=llm_model_id,
            collection_name=f"doc_{agent_run_item_id}",
            agent_run_item_id=agent_run_item_id,
        )
        try:
            crew_md = await self._kickoff_crew(
                pdf_path=pdf_path,
                question=question,
                llm_provider_id=llm_provider_id,
                llm_model_id=llm_model_id,
                agent_run_item_id=agent_run_item_id,
                seed_report=result.markdown_report,
            )
            if crew_md:
                result.markdown_report = crew_md
                result.stages.append(StageEvent(name="crewai", status="succeeded", detail="crew report"))
        except Exception as exc:
            raw = result.raw or {}
            raw["crewai_error"] = str(exc)[:500]
            result.raw = raw
        return result

    async def _kickoff_crew(
        self,
        *,
        pdf_path: str,
        question: str,
        llm_provider_id: str,
        llm_model_id: str,
        agent_run_item_id: UUID,
        seed_report: str,
    ) -> str:
        from crewai.tools import tool

        @tool("extract_pdf")
        def extract_pdf_tool(path: str) -> str:
            """Extract text from a bank-statement PDF path."""
            text, pages = extract_pdf(path)
            return f"pages={pages}\n{text[:12000]}"

        @tool("redact_pii")
        def redact_tool(text: str) -> str:
            """Redact PII from statement text."""
            return redact_pii(text)

        litellm_model, base_url, api_key = self._llm_registry.resolve(llm_provider_id, llm_model_id)
        llm = LLM(model=litellm_model, base_url=base_url, api_key=api_key)
        try:
            from crewai_skills_loader import load_skills

            skills = load_skills()
        except Exception:
            skills = []

        analyst = Agent(
            role="Financial Analyst",
            goal="Answer the user question using the extracted ledger",
            backstory="You analyse personal bank statements. Never invent amounts.",
            llm=llm,
            skills=skills or None,
            tools=[extract_pdf_tool, redact_tool],
        )
        formatter = Agent(
            role="Output Formatter",
            goal="Produce a clean Markdown report",
            backstory="You format financial reports.",
            llm=llm,
            skills=skills or None,
        )
        task1 = Task(
            description=(
                f"PDF path: {pdf_path}. Question: {question}. "
                f"Seed ledger report:\n{seed_report[:8000]}\n"
                "Use extract_pdf/redact_pii only if you need more context. "
                "Cross-check Opening + Credits - Debits = Closing."
            ),
            expected_output="Markdown financial report",
            agent=analyst,
            output_file=f"/tmp/report_{agent_run_item_id}.md",
        )
        task2 = Task(
            description="Apply output-format skill. Return only the final Markdown report.",
            expected_output="Final formatted markdown",
            agent=formatter,
        )
        crew = Crew(agents=[analyst, formatter], tasks=[task1, task2], process=Process.sequential, verbose=False)
        crew_result = await crew.kickoff_async(inputs={"pdf_path": pdf_path, "query": question})
        return getattr(crew_result, "raw", None) or str(crew_result)
