"""Agent + REAL tools (USE_MOCK=false behaviour) - owner: Nada.

Still no real LLM (scripted FakeLLM); only the tools are real.
* test_real_ml_*          : always runs (the model file models/churn_model.joblib is in the repo).
* test_real_all_three_*   : runs only with RUN_REAL_TOOLS=true (needs Chroma built + Neo4j up
                            for "ok"; if they are missing the tools must answer status=error and
                            the agent must still finish without crashing - both are accepted).
"""
import json
import os

import pytest
from langchain_core.messages import ToolMessage

from src import agent_tools
from src.agent_graph import new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text, tool_call

CUSTOMER = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}


def _payloads(call):
    return [json.loads(m.content) for m in call["messages"] if isinstance(m, ToolMessage)]


def test_real_ml_inside_the_agent(monkeypatch):
    real = pytest.importorskip("src.tools.ml_tool")
    monkeypatch.setattr(agent_tools, "_predict_churn", real.predict_churn)
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("done")])
    assert run_agent("predict", new_session(), llm=llm) == "done"
    out = _payloads(llm.calls[1])[0]
    assert out["status"] == "ok" and 0 <= out["churn_probability"] <= 1
    assert out["eligible_offers"] == ["12-Month Loyalty Discount", "Free Tech Support 3 Months",
                                      "Autopay Discount"]           # from shared/rules.py
    assert out == real.predict_churn(CUSTOMER)                       # agent passes it through untouched


def test_real_ml_errors_inside_the_agent(monkeypatch):
    real = pytest.importorskip("src.tools.ml_tool")
    monkeypatch.setattr(agent_tools, "_predict_churn", real.predict_churn)
    llm = FakeLLM([tool_call("predict_churn", features={**CUSTOMER, "Contract": "Yearly"}),
                   ai_text("invalid contract")])
    run_agent("predict", new_session(), llm=llm)
    assert _payloads(llm.calls[1])[0]["error_code"] == "INVALID_INPUT"


def test_real_ml_missing_model_file_is_tool_error_not_crash(monkeypatch, tmp_path):
    real = pytest.importorskip("src.tools.ml_tool")
    monkeypatch.setattr(real, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(real, "_MODEL", None)
    monkeypatch.setattr(agent_tools, "_predict_churn", real.predict_churn)
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("model missing")])
    assert run_agent("predict", new_session(), llm=llm) == "model missing"
    assert _payloads(llm.calls[1])[0]["error_code"] == "TOOL_ERROR"


@pytest.mark.skipif(os.getenv("RUN_REAL_TOOLS", "").lower() != "true",
                    reason="set RUN_REAL_TOOLS=true (needs Chroma DB built / Neo4j running for 'ok')")
def test_real_all_three_tools_inside_the_agent(monkeypatch):
    ml = pytest.importorskip("src.tools.ml_tool")
    vec = pytest.importorskip("src.tools.vector_tool")
    gr = pytest.importorskip("src.tools.graph_tool")
    monkeypatch.setattr(agent_tools, "_predict_churn", ml.predict_churn)
    monkeypatch.setattr(agent_tools, "_search_docs", vec.search_retention_docs)
    monkeypatch.setattr(agent_tools, "_query_graph", gr.query_graph)
    llm = FakeLLM([
        tool_call("predict_churn", features=CUSTOMER),
        tool_call("query_graph", query_type="offers_for_segment", name="Month-to-Month Customers"),
        tool_call("search_retention_docs", query="how to present the offer", k=3),
        ai_text("FINAL"),
    ])
    s = new_session()
    assert run_agent("full analysis", s, llm=llm) == "FINAL"
    statuses = {r["tool"]: r["output"]["status"] for r in s["last_run"]["tool_results"]}
    print("REAL TOOL STATUSES:", statuses)
    assert statuses["predict_churn"] == "ok"
    assert set(statuses.values()) <= {"ok", "error"}
    for r in s["last_run"]["tool_results"]:
        if r["output"]["status"] == "error":
            assert r["output"]["error_code"] in {"TOOL_ERROR", "NOT_FOUND", "INVALID_INPUT",
                                                 "MISSING_FIELDS"}
