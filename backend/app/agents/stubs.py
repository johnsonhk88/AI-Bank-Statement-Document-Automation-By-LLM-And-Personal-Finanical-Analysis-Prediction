from app.agents.base import AgentResult, BaseAgentAdapter


class HermesAdapter(BaseAgentAdapter):
    name = "hermes"
    display_name = "Hermes (Docker)"
    enabled = False
    description = "Coming soon"

    async def run(self, **kw) -> AgentResult:
        raise NotImplementedError
