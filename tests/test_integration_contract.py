"""The integration points the team leader (Reem) listed for the agent (owner: Nada).
One test group per point (1..7) of her message."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import SystemMessage

from src import agent_graph, agent_tools
from src.agent_graph import new_session, run_agent
from src.prompts import FINAL_ANSWER_INSTRUCTION, SYSTEM_PROMPT
from tests.fake_llm import FakeLLM, ai_text, tool_call

ROOT = Path(__file__).resolve().parents[1]
CUSTOMER = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}


# ---- (1) imports: only through agent_tools.py / prompts.py -----------------------------
def _imports_of(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.setdefault(node.module, set()).update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                found.setdefault(a.name, set())
    return found


def test_1_agent_graph_imports_through_agent_tools_and_prompts():
    imports = _imports_of(ROOT / "src" / "agent_graph.py")
    assert "ALL_TOOLS" in imports["src.agent_tools"]
    assert {"SYSTEM_PROMPT", "FINAL_ANSWER_INSTRUCTION"} <= imports["src.prompts"]


def test_1_agent_graph_never_imports_src_tools_or_mock_tools():
    for module in _imports_of(ROOT / "src" / "agent_graph.py"):
        assert not module.startswith("src.tools") and module != "src.mock_tools", module


def test_1_all_tools_is_the_three_tools():
    assert [t.name for t in agent_tools.ALL_TOOLS] == ["predict_churn", "search_retention_docs",
                                                       "query_graph"]


def test_1_bind_tools_receives_all_tools_and_system_prompt_is_sent():
    llm = FakeLLM([ai_text("hello")])
    run_agent("hi", new_session(), llm=llm)
    assert llm.bound_with == ["predict_churn", "search_retention_docs", "query_graph"]
    first = llm.calls[0]["messages"][0]
    assert isinstance(first, SystemMessage) and first.content.startswith(SYSTEM_PROMPT)


# ---- (2) mock: names, switch from the environment --------------------------------------
def test_2_mock_exposes_exactly_the_names_agent_tools_imports():
    from src import mock_tools
    import inspect
    assert list(inspect.signature(mock_tools.predict_churn).parameters) == ["features"]
    assert list(inspect.signature(mock_tools.search_retention_docs).parameters) == ["query", "k"]
    assert inspect.signature(mock_tools.search_retention_docs).parameters["k"].default == 4
    assert list(inspect.signature(mock_tools.query_graph).parameters) == ["query_type", "name"]


def _impl_modules(use_mock):
    code = ("import src.agent_tools as t; "
            "print(t.USE_MOCK, t._predict_churn.__module__, t._search_docs.__module__, "
            "t._query_graph.__module__)")
    env = {**os.environ, "USE_MOCK": use_mock}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    return out.stdout.split()


def test_2_use_mock_true_selects_the_mock_tools_without_code_changes():
    assert _impl_modules("true") == ["True", "src.mock_tools", "src.mock_tools", "src.mock_tools"]


def test_2_use_mock_false_selects_the_real_tools_without_code_changes():
    pytest.importorskip("neo4j")  # the real graph tool imports it
    assert _impl_modules("false") == ["False", "src.tools.ml_tool", "src.tools.vector_tool",
                                      "src.tools.graph_tool"]


# ---- (3) tool names and the arguments the LLM sends -------------------------------------
def test_3_tool_argument_names():
    args = {t.name: set(t.args) for t in agent_tools.ALL_TOOLS}
    assert args == {"predict_churn": {"features"}, "search_retention_docs": {"query", "k"},
                    "query_graph": {"query_type", "name"}}


def test_3_exact_payloads_from_the_plan_run_through_the_agent(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER),
                   tool_call("search_retention_docs", query="how to present an offer", k=4),
                   tool_call("query_graph", query_type="offers_for_segment", name="New Customers"),
                   ai_text("done")])
    s = new_session()
    run_agent("go", s, llm=llm)
    assert [r["output"]["status"] for r in s["last_run"]["tool_results"]] == ["ok"] * 3
    assert tool_spy.args_of("search_retention_docs") == [("how to present an offer", 4)]


# ---- (4) iteration 5: no tools + FINAL_ANSWER_INSTRUCTION --------------------------------
def test_4_iterations_1_to_4_use_tools_and_the_fifth_does_not():
    n = {"i": 0}

    def stubborn(bound, messages):
        if not bound:
            return ai_text("final")
        n["i"] += 1
        return tool_call("search_retention_docs", query=f"offer {n['i']}")

    llm = FakeLLM(default=stubborn)
    run_agent("search", new_session(), llm=llm)
    assert [c["bound"] for c in llm.calls] == [True, True, True, True, False]
    last = llm.calls[-1]["messages"]
    assert FINAL_ANSWER_INSTRUCTION in last[-1].content          # the FULL instruction text
    assert isinstance(last[0], SystemMessage)


# ---- (5) tool_node wraps execution + one retry for a malformed call ---------------------
def test_5_a_tool_that_raises_anyway_is_caught_by_the_tool_node(monkeypatch):
    monkeypatch.setattr(agent_tools, "_predict_churn", lambda f: (_ for _ in ()).throw(RuntimeError("x")))
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("survived")])
    assert run_agent("predict", new_session(), llm=llm) == "survived"


# ---- (6) logger interface ---------------------------------------------------------------
def test_6_log_iteration_gets_the_agreed_arguments(log_recorder):
    llm = FakeLLM([tool_call("search_retention_docs", query="offer"), ai_text("done")])
    run_agent("docs", new_session(), llm=llm)
    assert set(log_recorder[0]) == {"iteration", "action", "tool_name", "tool_input",
                                    "tool_output", "reasoning"}
    assert {r["action"] for r in log_recorder} <= {"tool_call", "ask_user", "final_answer"}


# ---- (7) run_agent ----------------------------------------------------------------------
def test_7_run_agent_signature_and_return_type():
    import inspect
    params = list(inspect.signature(agent_graph.run_agent).parameters)
    assert params[:2] == ["user_message", "session"]
    assert isinstance(run_agent("hi", new_session(), llm=FakeLLM([ai_text("x")])), str)
