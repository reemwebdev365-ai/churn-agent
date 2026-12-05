"""Tests of the LangGraph agent (src/agent_graph.py) - owner: Nada.

NO real LLM: a scripted FakeLLM (tests/fake_llm.py) plays the model, and the tools are the
mock tools (USE_MOCK=true, forced in conftest.py). Scenario numbers = section 11 of the plan.
"""
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src import agent_graph, agent_tools
from src.agent_graph import MAX_ITERATIONS, build_graph, new_session, run_agent
from tests.fake_llm import FakeLLM, ai_text, tool_call

CUSTOMER = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}


def tool_payloads(call):
    """JSON of every ToolMessage the LLM received in one call."""
    return [json.loads(m.content) for m in call["messages"] if isinstance(m, ToolMessage)]


def assert_tool_messages_paired(messages):
    """Every tool_call id of an AIMessage has its ToolMessage (otherwise the next LLM call breaks)."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                assert tc["id"] in answered


# ====================================================================== 1
def test_s1_complete_customer_full_flow(tool_spy, log_recorder):
    llm = FakeLLM([
        tool_call("predict_churn", features=CUSTOMER),
        tool_call("query_graph", query_type="offers_for_segment", name="Month-to-Month Customers"),
        tool_call("search_retention_docs", query="how to present an offer to the customer", k=3),
        ai_text("FINAL: High risk. Offers: 12-Month Loyalty Discount ..."),
    ])
    s = new_session()
    reply = run_agent("Customer: 5 months, month-to-month, 85 EGP, fiber, e-check. Churn risk?", s, llm=llm)

    assert reply.startswith("FINAL") and not llm.exhausted
    assert tool_spy.names == ["predict_churn", "query_graph", "search_retention_docs"]
    assert s["last_run"]["iterations"] == 4 and s["last_run"]["action"] == "final_answer"
    # the tool result reached the LLM as structured JSON
    first = tool_payloads(llm.calls[1])[0]
    assert first["status"] == "ok" and first["churn_probability"] == 0.7
    assert first["eligible_offers"] == ["12-Month Loyalty Discount", "Free Tech Support 3 Months",
                                        "Autopay Discount"]
    # logging: one record per iteration with number / action / tool input / tool output
    assert [(r["iteration"], r["action"], r["tool_name"]) for r in log_recorder] == [
        (1, "tool_call", "predict_churn"), (2, "tool_call", "query_graph"),
        (3, "tool_call", "search_retention_docs"), (4, "final_answer", None)]
    assert log_recorder[0]["tool_input"] == {"features": CUSTOMER}
    assert log_recorder[0]["tool_output"]["status"] == "ok"
    assert_tool_messages_paired(s["messages"])


# ====================================================================== 2
def test_s2_policy_only_stops_early(tool_spy):
    llm = FakeLLM([tool_call("search_retention_docs", query="how to communicate an offer"),
                   ai_text("Policy answer")])
    s = new_session()
    assert run_agent("How should we talk to the customer about an offer?", s, llm=llm) == "Policy answer"
    assert tool_spy.names == ["search_retention_docs"]          # no ML, no graph
    assert s["last_run"]["iterations"] == 2 < MAX_ITERATIONS    # stopped early


# ====================================================================== 3
def test_s3_missing_info_asks_once_then_continues(tool_spy, log_recorder):
    llm = FakeLLM([
        tool_call("predict_churn", features={"tenure": 5, "Contract": "Month-to-month"}),
        tool_call("predict_churn", features=CUSTOMER),
        ai_text("Now I can answer."),
    ])
    s = new_session()
    q = run_agent("Customer with 5 months on a month-to-month contract", s, llm=llm)

    # ONE question listing ALL the missing required fields (and nothing else)
    for field in ("MonthlyCharges", "InternetService", "PaymentMethod"):
        assert field in q
    assert "tenure" not in q and "Contract" not in q
    assert "Fiber optic" in q and "Electronic check" in q    # allowed values come from shared/rules.py
    assert tool_spy.names == []                              # predict_churn NOT called yet
    assert s["last_run"]["action"] == "ask_user" and log_recorder[-1]["action"] == "ask_user"

    # the user answers -> the conversation continues from the session
    reply = run_agent("85 EGP, fiber, electronic check", s, llm=llm)
    assert reply == "Now I can answer." and tool_spy.names == ["predict_churn"]
    turn2_prompt = llm.calls[1]["messages"]
    texts = [m.content for m in turn2_prompt if isinstance(m, HumanMessage)]
    assert "Customer with 5 months on a month-to-month contract" in texts[0]   # history kept
    assert any(isinstance(m, AIMessage) and "MonthlyCharges" in m.content for m in turn2_prompt)
    assert s["last_run"]["iterations"] == 2                  # counter was reset for turn 2


def test_s3_empty_features_asks_for_every_required_field(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features={})])
    q = run_agent("predict churn", new_session(), llm=llm)
    for field in ("tenure", "Contract", "MonthlyCharges", "InternetService", "PaymentMethod"):
        assert field in q
    assert tool_spy.names == []


def test_s3_question_is_in_arabic_when_user_writes_arabic():
    llm = FakeLLM([tool_call("predict_churn", features={"tenure": 5})])
    q = run_agent("عميل بقاله 5 شهور هيسيب الخدمة؟", new_session(), llm=llm)
    assert "ابعتهم كلهم في رسالة واحدة" in q and "Contract" in q


def test_s3_llm_plain_question_is_logged_as_ask_user(log_recorder):
    llm = FakeLLM([ai_text("What is the customer's monthly charge?")])
    s = new_session()
    run_agent("check this customer", s, llm=llm)
    assert s["last_run"]["action"] == "ask_user" and log_recorder[-1]["action"] == "ask_user"


# ====================================================================== 4
@pytest.mark.parametrize("patch,code", [({"Contract": "Yearly"}, "INVALID_INPUT"),
                                        ({"tenure": -5}, "INVALID_INPUT")])
def test_s4_invalid_input_no_crash(tool_spy, patch, code):
    bad = {**CUSTOMER, **patch}
    llm = FakeLLM([tool_call("predict_churn", features=bad),
                   ai_text("The data is invalid, please fix it.")])
    reply = run_agent("predict", new_session(), llm=llm)
    assert reply == "The data is invalid, please fix it."
    err = tool_payloads(llm.calls[1])[0]                   # the LLM saw the structured error
    assert err["status"] == "error" and err["error_code"] == code


def test_s4_same_failing_call_is_never_repeated(tool_spy):
    bad = {**CUSTOMER, "Contract": "Yearly"}
    llm = FakeLLM([tool_call("predict_churn", features=bad),
                   tool_call("predict_churn", features=bad),     # same input, same error
                   ai_text("Cannot predict with an invalid contract.")])
    s = new_session()
    run_agent("predict", s, llm=llm)
    assert tool_spy.names == ["predict_churn"]                   # executed only ONCE
    blocked = tool_payloads(llm.calls[2])[-1]
    assert blocked["status"] == "error" and blocked["repeat_blocked"] is True
    assert blocked["error_code"] == "INVALID_INPUT"


def test_s4_changed_input_after_error_is_allowed(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features={**CUSTOMER, "Contract": "Yearly"}),
                   tool_call("predict_churn", features=CUSTOMER),
                   ai_text("Fixed.")])
    run_agent("predict", new_session(), llm=llm)
    assert tool_spy.names == ["predict_churn", "predict_churn"]


def test_s4_bad_query_type_becomes_structured_error():
    llm = FakeLLM([tool_call("query_graph", query_type="nope", name="Basic"), ai_text("ok")])
    run_agent("graph", new_session(), llm=llm)
    err = tool_payloads(llm.calls[1])[0]
    assert err["error_code"] == "INVALID_INPUT" and "offers_for_plan" in err["names_valid"]


def test_s4_not_found_name_gives_valid_names_and_llm_can_fix_it(tool_spy):
    llm = FakeLLM([tool_call("query_graph", query_type="offers_for_plan", name="Gold"),
                   tool_call("query_graph", query_type="offers_for_plan", name="Premium"),
                   ai_text("Premium offers listed.")])
    run_agent("offers for Gold plan", new_session(), llm=llm)
    first = tool_payloads(llm.calls[1])[0]
    assert first["error_code"] == "NOT_FOUND" and "Premium" in first["names_valid"]
    assert tool_payloads(llm.calls[2])[-1]["status"] == "ok"


# ====================================================================== 5
def test_s5_neo4j_down_agent_continues_with_the_rest(tool_spy, monkeypatch):
    monkeypatch.setenv("MOCK_GRAPH_DOWN", "true")           # the mock behaves like "Neo4j is down"
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER),
                   tool_call("query_graph", query_type="offers_for_segment", name="New Customers"),
                   tool_call("search_retention_docs", query="how to present an offer"),
                   ai_text("Prediction + docs found; the graph (Neo4j) was unavailable.")])
    s = new_session()
    reply = run_agent("full analysis", s, llm=llm)
    assert "unavailable" in reply and tool_spy.names[-1] == "search_retention_docs"
    graph_out = tool_payloads(llm.calls[2])[-1]
    assert graph_out["status"] == "error" and graph_out["error_code"] == "TOOL_ERROR"
    assert s["last_run"]["iterations"] == 4


def test_tool_that_raises_does_not_crash_the_agent(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("neo4j exploded")
    monkeypatch.setattr(agent_tools, "_query_graph", boom)
    llm = FakeLLM([tool_call("query_graph", query_type="offers_for_plan", name="Basic"),
                   ai_text("could not reach the graph")])
    assert run_agent("offers for basic", new_session(), llm=llm) == "could not reach the graph"
    err = tool_payloads(llm.calls[1])[0]
    assert err["error_code"] == "TOOL_ERROR" and "ConnectionError" in err["message"]


def test_tool_returning_garbage_is_reported_as_tool_error(monkeypatch):
    monkeypatch.setattr(agent_tools, "_search_docs", lambda q, k=4: "not a dict")
    llm = FakeLLM([tool_call("search_retention_docs", query="offer"), ai_text("done")])
    run_agent("docs", new_session(), llm=llm)
    assert tool_payloads(llm.calls[1])[0]["error_code"] == "TOOL_ERROR"


# ====================================================================== 6
def _what_if_contract(messages):
    """Plays the LLM: reads the KNOWN CUSTOMER FEATURES from the prompt and changes ONLY Contract."""
    system = messages[0].content
    blob = system.split("conversation, JSON):\n")[1].split("\nFor a follow-up")[0]
    features = json.loads(blob)
    features["Contract"] = "Two year"
    return tool_call("predict_churn", features=features)


def test_s6_what_if_reuses_features_and_compares(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), ai_text("First result."),
                   _what_if_contract, ai_text("Two-year contract lowers the churn probability.")])
    s = new_session()
    run_agent("predict churn for this customer", s, llm=llm)
    assert "KNOWN CUSTOMER FEATURES" not in llm.calls[0]["messages"][0].content
    reply = run_agent("what if the contract was two year?", s, llm=llm)

    assert reply.startswith("Two-year") and tool_spy.names == ["predict_churn", "predict_churn"]
    (first,), (second,) = [a[0] for a in tool_spy.args_of("predict_churn")][:1], \
                          [a[0] for a in tool_spy.args_of("predict_churn")][1:]
    changed = {k for k in first if first[k] != second.get(k)}
    assert changed == {"Contract"} and second["Contract"] == "Two year"   # ONLY the contract changed
    # the LLM got both probabilities to compare (turn 1 in history + turn 2 tool result)
    p1 = tool_payloads(llm.calls[3])[0]["churn_probability"]
    p2 = tool_payloads(llm.calls[3])[-1]["churn_probability"]
    assert (p1, p2) == (0.7, 0.2) and p2 < p1
    assert s["customer_features"]["Contract"] == "Two year"               # remembered for next what-if


# ====================================================================== 7
def test_s7_five_iterations_max_last_one_without_tools(tool_spy, log_recorder):
    counter = {"n": 0}

    def stubborn(bound, messages):
        if not bound:
            return ai_text("FORCED: found X; still missing Y.")
        counter["n"] += 1
        return tool_call("search_retention_docs", query=f"offer number {counter['n']}")

    llm = FakeLLM(default=stubborn)
    s = new_session()
    reply = run_agent("keep searching forever", s, llm=llm)

    assert reply == "FORCED: found X; still missing Y."
    assert s["last_run"]["iterations"] == MAX_ITERATIONS == 5
    assert len(llm.bound_calls) == 4 and len(llm.unbound_calls) == 1     # iteration 5 = NO tools
    assert len(tool_spy.calls) == 4
    forced = llm.unbound_calls[0]["messages"]
    assert not any(isinstance(m, ToolMessage) for m in forced)           # plain history only
    assert "last allowed step" in forced[-1].content and "offer number 1" in forced[-1].content
    assert [r["iteration"] for r in log_recorder] == [1, 2, 3, 4, 5]
    assert log_recorder[-1]["action"] == "final_answer"


@pytest.mark.parametrize("last_step", [RuntimeError("503 service down"),
                                       tool_call("search_retention_docs", query="again")])
def test_s7_forced_answer_falls_back_to_a_deterministic_summary(last_step):
    n = {"i": 0}

    def default(bound, messages):
        if not bound:
            if isinstance(last_step, Exception):
                raise last_step
            return last_step            # a stubborn model that still asks for a tool at iteration 5
        n["i"] += 1
        return tool_call("search_retention_docs", query=f"offer {n['i']}")

    s = new_session()
    reply = run_agent("search", s, llm=FakeLLM(default=default))
    assert s["last_run"]["iterations"] == 5
    assert "Found:" in reply and "offer_1.md" in reply and "max iterations reached" in reply
    assert "estimate" in reply


# ====================================================================== 8
def test_s8_out_of_scope_no_tools(tool_spy, log_recorder):
    llm = FakeLLM([ai_text("Sorry, I only help with churn and retention offers.")])
    s = new_session()
    reply = run_agent("What is the capital of France?", s, llm=llm)
    assert reply.startswith("Sorry") and tool_spy.calls == []
    assert s["last_run"]["iterations"] == 1
    assert [r["action"] for r in log_recorder] == ["final_answer"]


# ============================================================ malformed LLM calls
def _invalid_call():
    return AIMessage(content="", invalid_tool_calls=[{
        "name": "predict_churn", "args": "{bad json", "id": "x1", "error": "bad json",
        "type": "invalid_tool_call"}])


def test_malformed_call_is_retried_once_and_does_not_use_an_iteration(tool_spy):
    llm = FakeLLM([_invalid_call(), tool_call("search_retention_docs", query="offer"), ai_text("ok")])
    s = new_session()
    assert run_agent("docs", s, llm=llm) == "ok"
    assert len(llm.calls) == 3 and tool_spy.names == ["search_retention_docs"]
    assert "malformed" in llm.calls[1]["messages"][-1].content           # retry carried a notice
    assert s["last_run"]["iterations"] == 2                              # retry did not cost one


def test_malformed_twice_gives_safe_final_answer(tool_spy):
    llm = FakeLLM([_invalid_call(), _invalid_call()])
    s = new_session()
    reply = run_agent("docs", s, llm=llm)
    assert len(llm.calls) == 2 and tool_spy.calls == []                   # retried ONCE only
    assert "I could not complete the analysis" in reply and "malformed" in reply
    assert s["last_run"]["action"] == "final_answer"


def test_unknown_tool_name_counts_as_malformed(tool_spy):
    llm = FakeLLM([tool_call("delete_database", x=1), tool_call("search_retention_docs", query="offer"),
                   ai_text("ok")])
    assert run_agent("docs", new_session(), llm=llm) == "ok"
    assert tool_spy.names == ["search_retention_docs"]


def test_provider_tool_use_failed_error_is_retried_once():
    err = RuntimeError("Error code: 400 - {'error': {'code': 'tool_use_failed', "
                       "'message': 'Failed to call a function'}}")
    llm = FakeLLM([err, ai_text("recovered")])
    assert run_agent("hi", new_session(), llm=llm) == "recovered" and len(llm.calls) == 2


def test_only_one_malformed_retry_per_user_message(tool_spy):
    llm = FakeLLM([_invalid_call(),                                       # -> retry #1 (allowed)
                   tool_call("search_retention_docs", query="offer"),
                   _invalid_call()])                                      # -> NO second retry
    reply = run_agent("docs", new_session(), llm=llm)
    assert len(llm.calls) == 3 and "I could not complete the analysis" in reply
    assert "search_retention_docs" in reply                               # keeps what was found


def test_empty_llm_response_is_treated_as_malformed():
    llm = FakeLLM([ai_text("   "), ai_text("real answer")])
    assert run_agent("hi", new_session(), llm=llm) == "real answer"


def test_coerce_json_string_arguments():
    raw = SimpleNamespace(content="", invalid_tool_calls=[], tool_calls=[
        {"name": "predict_churn", "args": json.dumps({"features": json.dumps(CUSTOMER)}), "id": None}])
    ai, reason = agent_graph._coerce_ai(raw)
    assert reason is None and ai.tool_calls[0]["args"]["features"] == CUSTOMER and ai.tool_calls[0]["id"]
    bad = SimpleNamespace(content="", invalid_tool_calls=[],
                          tool_calls=[{"name": "predict_churn", "args": "{oops", "id": "1"}])
    assert agent_graph._coerce_ai(bad)[1] is not None


def test_features_sent_as_json_string_still_work(tool_spy, monkeypatch):
    """Groq sometimes sends `features` as a string: the agent parses it before calling the tool."""
    raw = SimpleNamespace(content="", invalid_tool_calls=[], tool_calls=[
        {"name": "predict_churn", "args": {"features": json.dumps(CUSTOMER)}, "id": "t1"}])
    seq = iter([raw, ai_text("done")])

    class StringArgsLLM(FakeLLM):
        def _respond(self, bound, messages):
            self.calls.append({"bound": bound, "messages": list(messages)})
            return next(seq)

    llm = StringArgsLLM()
    assert run_agent("predict", new_session(), llm=llm) == "done"
    assert tool_payloads(llm.calls[1])[0]["status"] == "ok"


# ===================================================== LLM failures / bad usage
def test_llm_error_mid_conversation_keeps_what_was_found(tool_spy):
    llm = FakeLLM([tool_call("predict_churn", features=CUSTOMER), RuntimeError("429 rate limit")])
    reply = run_agent("predict", new_session(), llm=llm)
    assert "predict_churn: prediction=Churn" in reply and "429 rate limit" in reply


def test_arabic_fallback_text():
    llm = FakeLLM([RuntimeError("down")])
    assert "معرفتش أكمّل" in run_agent("ازيك", new_session(), llm=llm)


@pytest.mark.parametrize("bad", ["", "   ", None, 123, []])
def test_invalid_user_message_never_calls_the_llm(bad):
    llm, s = FakeLLM(), new_session()
    reply = run_agent(bad, s, llm=llm)
    assert isinstance(reply, str) and reply and llm.calls == [] and s["messages"] == []


def test_missing_api_key_is_a_polite_message_not_a_crash(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = new_session()
    reply = run_agent("hello", s)                      # no llm injected -> get_llm() fails
    assert "GROQ_API_KEY" in reply and len(s["messages"]) == 2


def test_graph_crash_is_caught(monkeypatch):
    class Exploding(FakeLLM):
        def bind_tools(self, tools, **kw):
            raise ValueError("cannot bind")
    reply = run_agent("hello", new_session(), llm=Exploding())
    assert "could not start" in reply


def test_session_none_is_accepted():
    assert run_agent("hi", None, llm=FakeLLM([ai_text("hello")])) == "hello"


# ============================================ session persistence / iteration reset
def test_session_persists_history_without_system_prompt():
    llm = FakeLLM([tool_call("search_retention_docs", query="offer"), ai_text("A1"), ai_text("A2")])
    s = new_session()
    run_agent("Q1", s, llm=llm)
    n_after_first = len(s["messages"])
    run_agent("Q2", s, llm=llm)
    assert n_after_first == 4 and len(s["messages"]) == 6               # Human, AI(tc), Tool, AI, Human, AI
    assert not any(isinstance(m, SystemMessage) for m in s["messages"])
    assert [m.content for m in s["messages"] if isinstance(m, HumanMessage)] == ["Q1", "Q2"]
    assert_tool_messages_paired(s["messages"])
    # the LLM of turn 2 saw the whole of turn 1
    assert len([m for m in llm.calls[-1]["messages"] if not isinstance(m, SystemMessage)]) == 5


def test_iteration_counter_resets_on_every_new_user_message():
    n = {"i": 0}

    def three_searches_then_answer(bound, messages):
        n["i"] += 1
        return tool_call("search_retention_docs", query=f"q{n['i']}") if n["i"] <= 2 else ai_text("done")

    llm = FakeLLM(default=three_searches_then_answer)
    s = new_session()
    run_agent("first", s, llm=llm)
    assert s["last_run"]["iterations"] == 3
    llm2 = FakeLLM([ai_text("short")])
    run_agent("second", s, llm=llm2)
    assert s["last_run"]["iterations"] == 1                              # NOT 4


def test_two_sessions_do_not_share_state():
    a, b = new_session(), new_session()
    run_agent("hello a", a, llm=FakeLLM([ai_text("A")]))
    run_agent("hello b", b, llm=FakeLLM([ai_text("B")]))
    assert len(a["messages"]) == len(b["messages"]) == 2 and a["messages"][0].content == "hello a"


# ======================================================================= structure
def test_graph_has_the_required_nodes_and_edges():
    g = build_graph(FakeLLM()).get_graph()
    assert {"node_llm", "node_tool"} <= set(g.nodes)
    edges = {(e.source, e.target, e.conditional) for e in g.edges}
    assert ("node_llm", "node_tool", True) in edges and ("node_tool", "node_llm", False) in edges
    assert ("node_llm", "__end__", True) in edges


# =========================================================================== logger
def test_logger_uses_mostafa_logger_when_available(monkeypatch):
    calls = []
    fake_module = SimpleNamespace(log_iteration=lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(agent_graph.importlib, "import_module", lambda name: fake_module)
    agent_graph._log(2, "tool_call", "query_graph", {"a": 1}, {"status": "ok"}, "why")
    assert calls == [((2, "tool_call", "query_graph", {"a": 1}, {"status": "ok"}), {"reasoning": "why"})]


def test_logger_falls_back_when_src_logger_is_a_stub(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(agent_graph.importlib, "import_module", lambda name: SimpleNamespace())
    assert agent_graph._get_log_fn() is agent_graph._fallback_log_iteration
    agent_graph._log(1, "final_answer", None, None, {"answer": "x"})
    files = list((tmp_path / "logs").glob("*.jsonl"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])["action"] == "final_answer"
    assert "[iter 1] final_answer" in capsys.readouterr().out


def test_logger_failure_never_breaks_the_agent(monkeypatch):
    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(agent_graph, "_get_log_fn", lambda: broken)
    assert run_agent("hi", new_session(), llm=FakeLLM([ai_text("fine")])) == "fine"
