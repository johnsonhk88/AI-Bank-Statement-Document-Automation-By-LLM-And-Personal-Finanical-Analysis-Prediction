from uuid import UUID

from app.agents.base import AgentResult, BaseAgentAdapter, StageEvent
from app.pipeline.extract import extract_pdf
from app.pipeline.redact import redact_pii
from app.pipeline.run import run_pipeline


class DeepAgentsAdapter(BaseAgentAdapter):
    name = "deep-agents"
    display_name = "Deep Agents (LangChain)"
    enabled = True
    description = "Shared pipeline plus a Deep Agents / tool-calling loop for the question"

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
            extra = await self._deep_loop(
                pdf_path=pdf_path,
                question=question,
                llm_provider_id=llm_provider_id,
                llm_model_id=llm_model_id,
                seed_report=result.markdown_report,
            )
            if extra:
                result.markdown_report = extra
                result.stages.append(StageEvent(name="deep-agents", status="succeeded", detail="tool loop"))
        except Exception as exc:
            raw = result.raw or {}
            raw["deep_agents_error"] = str(exc)[:500]
            result.raw = raw
            result.stages.append(StageEvent(name="deep-agents", status="skipped", detail=str(exc)[:180]))
        return result

    async def _deep_loop(
        self,
        *,
        pdf_path: str,
        question: str,
        llm_provider_id: str,
        llm_model_id: str,
        seed_report: str,
    ) -> str | None:
        try:
            from deepagents import create_deep_agent
        except Exception:
            return await self._litellm_tools(pdf_path, question, llm_provider_id, llm_model_id, seed_report)

        from app.agents.llm_provider import LLMProviderRegistry

        model, base_url, api_key = LLMProviderRegistry().resolve(llm_provider_id, llm_model_id)

        def pdf_extract(path: str) -> str:
            """Extract text from a bank-statement PDF."""
            text, _pages = extract_pdf(path)
            return text[:12000]

        def pii_redact(text: str) -> str:
            """Redact PII from text."""
            return redact_pii(text)

        agent = create_deep_agent(
            model=model,
            tools=[pdf_extract, pii_redact],
            system_prompt=(
                "You are a bank-statement assistant. Use tools if needed. "
                "Never invent amounts. Prefer the seed ledger."
            ),
        )
        prompt = (
            f"PDF: {pdf_path}\nQuestion: {question}\n\nSeed ledger:\n{seed_report[:8000]}\n"
            "Answer in Markdown."
        )
        invoke = getattr(agent, "ainvoke", None) or getattr(agent, "invoke")
        payload = {"messages": [{"role": "user", "content": prompt}]}
        if getattr(agent, "ainvoke", None):
            out = await invoke(payload)
        else:
            out = invoke(payload)
        messages = out.get("messages") if isinstance(out, dict) else None
        if messages:
            last = messages[-1]
            return getattr(last, "content", None) or str(last)
        return str(out) if out else None

    async def _litellm_tools(
        self,
        pdf_path: str,
        question: str,
        llm_provider_id: str,
        llm_model_id: str,
        seed_report: str,
    ) -> str | None:
        from app.agents.llm_provider import LLMProviderRegistry
        from app.pipeline.analyze import refine_report_with_llm
        from app.pipeline.verify import verify_and_facts

        model, base_url, api_key = LLMProviderRegistry().resolve(llm_provider_id, llm_model_id)
        text, _pages = extract_pdf(pdf_path)
        redacted = redact_pii(text)
        return await refine_report_with_llm(
            facts=verify_and_facts([], redacted),
            transactions=[],
            question=question + "\n\nSeed report:\n" + seed_report[:6000],
            redacted_text=redacted,
            llm_model=model,
            base_url=base_url,
            api_key=api_key,
        )
