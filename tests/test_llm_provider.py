"""get_llm(): provider switch (groq / ollama) - no network needed."""
import pytest

from src import agent_graph


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    agent_graph._LLM_CACHE.clear()
    for var in ("LLM_PROVIDER", "GROQ_API_KEY", "LLM_MODEL", "OLLAMA_MODEL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    yield
    agent_graph._LLM_CACHE.clear()


def test_default_provider_is_groq_and_needs_a_key():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        agent_graph.get_llm()


def test_groq_uses_llm_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    llm = agent_graph.get_llm()
    assert type(llm).__name__ == "ChatGroq"
    assert llm.model_name == "openai/gpt-oss-20b"


def test_ollama_needs_no_groq_key_and_uses_defaults(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    llm = agent_graph.get_llm()
    assert type(llm).__name__ == "ChatOllama"
    assert llm.model == agent_graph.DEFAULT_OLLAMA_MODEL
    assert llm.base_url == agent_graph.DEFAULT_OLLAMA_URL
    assert llm.temperature == 0


def test_ollama_reads_model_and_url_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Ollama")  # case-insensitive
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9999")
    llm = agent_graph.get_llm()
    assert llm.model == "qwen2.5:7b" and llm.base_url == "http://127.0.0.1:9999"


def test_ollama_model_supports_bind_tools(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    from src.agent_tools import ALL_TOOLS
    assert agent_graph.get_llm().bind_tools(ALL_TOOLS) is not None


def test_unknown_provider_gives_a_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
        agent_graph.get_llm()


def test_run_agent_survives_unreachable_ollama(monkeypatch):
    """No Ollama server running -> a polite message, never a crash."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")  # nothing listens here
    reply = agent_graph.run_agent("hi", agent_graph.new_session())
    assert isinstance(reply, str) and reply.strip()
