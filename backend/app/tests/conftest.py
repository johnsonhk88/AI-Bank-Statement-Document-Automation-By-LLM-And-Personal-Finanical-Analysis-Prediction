import os
import sys
from unittest.mock import MagicMock

os.environ.setdefault("STORAGE_BACKEND", "local")

_mock_modules = [
    "crewai",
    "crewai.skills",
    "crewai.tools",
    "crewai_skills_loader",
    "instructor",
    "litellm",
    "langchain_huggingface",
    "langchain_qdrant",
    "langchain_text_splitters",
    "deepagents",
]


def _passthrough_decorator(*args, **kwargs):
    def deco(fn):
        return fn

    if args and callable(args[0]) and not kwargs:
        return args[0]
    return deco


for _mod in _mock_modules:
    sys.modules[_mod] = MagicMock()

sys.modules["crewai"].Process.sequential = "sequential"
sys.modules["crewai.tools"].tool = _passthrough_decorator

import pytest  # noqa: E402
