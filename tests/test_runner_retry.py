"""One retry when the local Ollama runner dies; no retry for other errors."""
from src.agent_graph import new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text


def test_runner_crash_is_retried_once(monkeypatch):
    monkeypatch.setattr("src.agent_graph.time.sleep", lambda s: None)
    llm = FakeLLM([RuntimeError("llama-server process has terminated: exit status 0xc0000409"),
                   ai_text("Sorry, that is out of scope.")])
    reply = run_agent("hello there", new_session(), llm=llm)
    assert "scope" in reply and len(llm.calls) == 2


def test_runner_crash_twice_gives_a_safe_answer(monkeypatch):
    monkeypatch.setattr("src.agent_graph.time.sleep", lambda s: None)
    llm = FakeLLM([RuntimeError("llama-server process has terminated"),
                   RuntimeError("llama-server process has terminated")])
    reply = run_agent("hello there", new_session(), llm=llm)
    assert "could not complete" in reply.lower() and len(llm.calls) == 2


def test_other_errors_are_not_retried():
    llm = FakeLLM([RuntimeError("429 rate limit")])
    run_agent("hello there", new_session(), llm=llm)
    assert len(llm.calls) == 1
