"""Guided mode: deterministic first step + before/after for what-if. FakeLLM, mock tools."""
import pytest

from src import agent_graph
from src.agent_graph import _extract_customer, new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text, tool_call

FULL = ("Customer: tenure 5 months, Month-to-month contract, 85 monthly charges, Fiber optic, "
        "Electronic check. Will they churn and what offer do you recommend?")


@pytest.fixture
def guided(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_GUIDED", raising=False)


def test_out_of_scope_is_refused_by_code_in_the_users_language(guided, tool_spy):
    llm = FakeLLM([])
    en = run_agent("What is the capital of France?", new_session(), llm=llm)
    ar = run_agent("إيه عاصمة فرنسا؟", new_session(), llm=llm)
    assert "outside my scope" in en and "Paris" not in en
    assert "خارج نطاق" in ar and llm.calls == [] and tool_spy.names == []


def test_missing_fields_question_is_built_by_code(guided, tool_spy):
    llm = FakeLLM([])
    reply = run_agent("A customer has a Month-to-month contract and pays 70 per month. Will they churn?",
                      new_session(), llm=llm)
    assert llm.calls == [] and tool_spy.names == []
    for field in ("tenure", "InternetService", "PaymentMethod"):
        assert field in reply
    assert "Contract" not in reply.split("still need")[1]      # already given


def test_invalid_contract_is_asked_again_not_replaced(guided, tool_spy):
    llm = FakeLLM([])
    reply = run_agent("Customer: tenure 5 months, Weekly contract, 85 monthly charges, Fiber optic, "
                      "Electronic check. Will they churn?", new_session(), llm=llm)
    assert tool_spy.names == [] and "Contract" in reply


def test_policy_question_still_goes_to_the_model(guided, tool_spy):
    llm = FakeLLM([tool_call("search_retention_docs", query="communication", k=3), ai_text("tips")])
    reply = run_agent("How should I talk to a customer when I present a retention offer?",
                      new_session(), llm=llm)
    assert reply == "tips" and tool_spy.names == ["search_retention_docs"]


def test_what_if_shows_before_and_after_and_what_changed(guided, tool_spy):
    s = new_session()
    run_agent(FULL, s, llm=FakeLLM([ai_text("rec1")]))
    two = {"tenure": 5, "Contract": "Two year", "MonthlyCharges": 85.0,
           "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}
    llm = FakeLLM([tool_call("predict_churn", features=two), ai_text("rec2")])
    reply = run_agent("What if this customer had a Two year contract instead?", s, llm=llm)
    assert "Before → After" in reply and "70%" in reply and "20%" in reply
    assert "Contract: Month-to-month → Two year" in reply


def test_first_customer_has_no_before_after(guided, tool_spy):
    reply = run_agent(FULL, new_session(), llm=FakeLLM([ai_text("rec")]))
    assert "Before" not in reply and tool_spy.names[0] == "predict_churn"


def test_extract_customer_fields():
    f = _extract_customer(FULL)
    assert f["tenure"] == 5 and f["MonthlyCharges"] == 85.0 and f["Contract"] == "Month-to-month"
    assert _extract_customer("How many offers can we present?") == {}
