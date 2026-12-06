"""The model must not silently change a value the user wrote (e.g. Weekly -> Month-to-month)."""
from src.agent_graph import _extract_partial, new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text, tool_call

C = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
     "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}


def test_substituted_contract_is_not_sent_to_the_tool(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=C)])
    reply = run_agent("Customer: tenure 5 months, Weekly contract, 85 monthly charges, "
                      "Fiber optic, Electronic check. Will they churn?", new_session(), llm=llm)
    assert tool_spy.names == []
    assert "Contract" in reply and "Month-to-month" in reply and "Two year" in reply


def test_synonyms_are_accepted(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=C), ai_text("done")])
    run_agent("Customer: 5 months, monthly contract, 85 charges, fiber, e-check. Churn?",
              new_session(), llm=llm)
    assert tool_spy.names[0] == "predict_churn"


def test_what_if_reusing_old_values_is_allowed(tool_spy):
    s = new_session()
    run_agent("Customer: 5 months, month-to-month contract, 85, fiber optic, electronic check.",
              s, llm=FakeLLM([tool_call("predict_churn", features=C), ai_text("one")]))
    llm = FakeLLM([tool_call("predict_churn", features={**C, "Contract": "Two year"}), ai_text("two")])
    run_agent("What if this customer had a Two year contract instead?", s, llm=llm)
    assert tool_spy.names.count("predict_churn") == 2


def test_arabic_messages_are_not_blocked(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=C), ai_text("تم")])
    run_agent("عميل مدته 5 شهور، عقده شهري، فاتورته 85، الإنترنت Fiber optic، وبيدفع Electronic check",
              new_session(), llm=llm)
    assert tool_spy.names[0] == "predict_churn"


def test_partial_extraction():
    assert _extract_partial("1-year contract, bank transfer, DSL")["Contract"] == "One year"
    assert _extract_partial("weekly contract") == {}
