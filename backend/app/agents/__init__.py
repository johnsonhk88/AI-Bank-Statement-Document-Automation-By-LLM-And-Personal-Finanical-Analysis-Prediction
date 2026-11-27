from app.agents.registry import agent_registry
from app.agents.pipeline_adapter import PipelineAdapter
from app.agents.crewai.adapter import CrewAIAdapter
from app.agents.deep_agents.adapter import DeepAgentsAdapter
from app.agents.stubs import HermesAdapter

agent_registry.register(PipelineAdapter())
agent_registry.register(CrewAIAdapter())
agent_registry.register(DeepAgentsAdapter())
agent_registry.register(HermesAdapter())
