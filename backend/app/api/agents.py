from fastapi import APIRouter

from app.agents.registry import agent_registry
from app.agents.base import AgentInfo

router = APIRouter(prefix="/api/agents", tags=["agents"])


@router.get("", response_model=list[AgentInfo])
async def list_agents():
    return agent_registry.list()
