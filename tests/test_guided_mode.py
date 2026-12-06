"""Guided (fixed-order) offline mode - only when LLM_PROVIDER=ollama. FakeLLM, mock tools."""
import pytest

from src import agent_graph
from src.agent_graph import new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text, tool_call

CUSTOMER = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}
MSG = "Customer: 5 months, month-to-month, 85, fiber, e-check. Will they churn and which offer?"


@pytest.fixture
def guided(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_GUIDED", raising=False)


def test_tools_run_in_fixed_order_and_llm_only_writes(guided, tool_spy):
    # The model only asks for predict_churn (and would then stop): the CODE does the rest.
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER),
                   ai_text("Offer the 12-Month Loyalty Discount only.")])
    s = new_session()
    reply = run_agent(MSG, s, llm=llm)
    assert tool_spy.names[0] == "predict_churn"
    assert tool_spy.names.count("query_graph") == 1
    assert tool_spy.names.count("search_retention_docs") == 2
    assert tool_spy.args_of("query_graph")[0] == ("offers_for_plan", "Premium")
    assert not llm.exhausted and len(llm.calls) == 2   # predict step + final writing only
    assert llm.calls[1]["bound"] is False               # writing step has no tools
    assert "Offer the 12-Month Loyalty Discount only." in reply
    # facts come from the tools, not from the model
    assert "70%" in reply and "High" in reply and "Premium" in reply
    assert "Contract_Month-to-month" in reply
    assert "Contract is Month-to-month" in reply        # graph eligibility condition
    assert s["last_run"]["iterations"] <= 5


def test_writing_prompt_carries_offer_limit_by_risk(guided, tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("ok")])
    run_agent(MSG, new_session(), llm=llm)
    prompt = llm.calls[1]["messages"][-1].content
    assert "at most 2" in prompt and "High" in prompt


def test_empty_model_answer_still_gives_facts(guided, tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("")])
    reply = run_agent(MSG, new_session(), llm=llm)
    assert "70%" in reply and "12-Month Loyalty Discount" in reply


def test_arabic_user_gets_arabic_facts(guided, tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("توصية")])
    reply = run_agent("عميل: 5 شهور، شهر بشهر، 85، فايبر، إلكتروني. هيلغي؟", new_session(), llm=llm)
    assert "احتمال الإلغاء" in reply and "التوصية" in reply


def test_graph_down_does_not_repeat_and_still_answers(guided, tool_spy, monkeypatch):
    monkeypatch.setenv("MOCK_GRAPH_DOWN", "1")
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("rec")])
    reply = run_agent(MSG, new_session(), llm=llm)
    assert tool_spy.names.count("query_graph") <= 1
    assert "70%" in reply and "rec" in reply


def test_out_of_scope_and_missing_fields_untouched(guided, tool_spy):
    llm = FakeLLM([ai_text("Sorry, that is out of scope.")])
    assert run_agent("What is the weather in France?", new_session(), llm=llm) \
        == "Sorry, that is out of scope."
    assert tool_spy.names == []
    llm = FakeLLM([tool_call("predict_churn", features={"tenure": 5})])
    reply = run_agent("customer 5 months", new_session(), llm=llm)
    assert tool_spy.names == [] and "still need" in reply


def test_policy_only_question_is_not_forced(guided, tool_spy):
    llm = FakeLLM([tool_call("search_retention_docs", query="how many offers", k=4),
                   ai_text("Max two offers.")])
    reply = run_agent("How many offers can we present?", new_session(), llm=llm)
    assert reply == "Max two offers."
    assert tool_spy.names == ["search_retention_docs"]


def test_can_be_disabled(guided, tool_spy, monkeypatch):
    monkeypatch.setenv("OLLAMA_GUIDED", "0")
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("model decided to stop")])
    reply = run_agent(MSG, new_session(), llm=llm)
    assert reply == "model decided to stop" and tool_spy.names == ["predict_churn"]


def test_not_active_for_groq(tool_spy, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert agent_graph._guided_enabled() is False


def test_ollama_num_ctx_default_and_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(agent_graph, "_LLM_CACHE", {})
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    assert agent_graph.get_llm().num_ctx == 8192
    monkeypatch.setenv("OLLAMA_NUM_CTX", "6000")
    assert agent_graph.get_llm().num_ctx == 6000
