def test_registry_enables_selectable_harnesses():
    import app.agents  # noqa: F401 — register adapters
    from app.agents.registry import agent_registry

    names = {a.name: a.enabled for a in agent_registry.list()}
    assert names["pipeline"] is True
    assert names["crewai"] is True
    assert names["deep-agents"] is True
    assert names["hermes"] is False
