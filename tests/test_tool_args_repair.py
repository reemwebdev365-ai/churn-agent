"""predict_churn argument repair for small local models (flat args / JSON-string features)."""
import json

import pytest

from src import agent_graph
from src.agent_graph import _normalize_predict_args, new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text, tool_call

CUSTOMER = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}


def test_correct_call_is_untouched():
    args = {"features": dict(CUSTOMER)}
    assert _normalize_predict_args(args) == args


def test_flat_arguments_are_wrapped_in_features():
    assert _normalize_predict_args(dict(CUSTOMER)) == {"features": CUSTOMER}


def test_json_string_features_are_parsed():
    out = _normalize_predict_args({"features": json.dumps(CUSTOMER)})
    assert out == {"features": CUSTOMER}


def test_genuinely_missing_fields_stay_missing():
    out = _normalize_predict_args({"features": {"Contract": "Month-to-month"}})
    assert out == {"features": {"Contract": "Month-to-month"}}


def test_garbage_is_left_for_the_tool_layer():
    assert _normalize_predict_args({"features": "not json"}) == {"features": "not json"}
    assert _normalize_predict_args("weird") == "weird"


def test_agent_does_not_ask_again_when_the_model_sent_flat_args(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", **CUSTOMER), ai_text("FINAL: High risk.")])
    s = new_session()
    reply = run_agent("Customer: 5 months, month-to-month, 85, fiber, e-check.", s, llm=llm)
    assert reply.startswith("FINAL")
    assert tool_spy.names == ["predict_churn"]
    assert s["last_run"]["action"] == "final_answer"


def test_agent_still_asks_when_fields_are_really_missing(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", Contract="Month-to-month", MonthlyCharges=70)])
    s = new_session()
    reply = run_agent("Month-to-month, 70 per month. Churn?", s, llm=llm)
    assert s["last_run"]["action"] == "ask_user"
    assert "tenure" in reply and "InternetService" in reply and "PaymentMethod" in reply
    assert tool_spy.names == []
