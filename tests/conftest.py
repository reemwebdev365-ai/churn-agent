"""Shared pytest setup for the agent tests (owner: Nada).

* USE_MOCK is forced to "true" BEFORE src.agent_tools is imported, so the agent
  tests never touch Chroma / Neo4j / Groq even if a developer's .env says false.
* The fallback logger writes into a temp folder, never into the real logs/ folder.
"""
import os

os.environ["USE_MOCK"] = "true"
os.environ.pop("MOCK_GRAPH_DOWN", None)

import pytest  # noqa: E402

from src import agent_graph  # noqa: E402
from src import agent_tools  # noqa: E402


@pytest.fixture(autouse=True)
def _force_groq_provider(monkeypatch):
    """A developer's .env may say LLM_PROVIDER=ollama; the tests must not depend on that."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")


@pytest.fixture(autouse=True)
def _isolate_logging(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_graph, "ROOT", tmp_path)
    monkeypatch.delenv("MOCK_GRAPH_DOWN", raising=False)


@pytest.fixture
def log_recorder(monkeypatch):
    """Replaces the logger with a recorder -> list of dicts, one per log_iteration call."""
    records = []

    def fake_log(iteration, action, tool_name, tool_input, tool_output, reasoning=None):
        records.append({"iteration": iteration, "action": action, "tool_name": tool_name,
                        "tool_input": tool_input, "tool_output": tool_output,
                        "reasoning": reasoning})

    monkeypatch.setattr(agent_graph, "_get_log_fn", lambda: fake_log)
    return records


class ToolSpy:
    """Counts the REAL calls that reach the underlying tool functions."""

    def __init__(self):
        self.calls = []  # [(tool_name, args_tuple)]

    @property
    def names(self):
        return [c[0] for c in self.calls]

    def args_of(self, name):
        return [c[1] for c in self.calls if c[0] == name]


@pytest.fixture
def tool_spy(monkeypatch):
    spy = ToolSpy()
    for attr, name in (("_predict_churn", "predict_churn"),
                       ("_search_docs", "search_retention_docs"),
                       ("_query_graph", "query_graph")):
        original = getattr(agent_tools, attr)

        def make(orig, tool_name):
            def wrapper(*args, **kwargs):
                spy.calls.append((tool_name, args))
                return orig(*args, **kwargs)
            return wrapper

        monkeypatch.setattr(agent_tools, attr, make(original, name))
    return spy
