"""Unit tests for src/mock_tools.py (no LLM, no Chroma, no Neo4j) - owner: Nada."""
import pytest

from shared.rules import OFFERS, PLANS, SEGMENTS
from src import mock_tools as m

CUSTOMER = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}

OK_KEYS = {"status", "prediction", "churn_probability", "risk_level", "top_factors",
           "segments", "plan", "eligible_offers", "assumed_defaults"}


# ----------------------------------------------------------- predict_churn
def test_predict_ok_shape_and_rules():
    r = m.predict_churn(CUSTOMER)
    assert set(r) == OK_KEYS and r["status"] == "ok"
    assert r["prediction"] in ("Churn", "No Churn")
    assert 0 <= r["churn_probability"] <= 1
    assert r["risk_level"] in ("Low", "Medium", "High")
    # everything below comes from shared/rules.py
    assert r["segments"] == ["New Customers", "High-Spend Customers", "Month-to-Month Customers"]
    assert r["plan"] == "Premium"
    assert r["eligible_offers"] == ["12-Month Loyalty Discount", "Free Tech Support 3 Months",
                                    "Autopay Discount"]
    assert r["assumed_defaults"] == {"TechSupport": "No", "OnlineSecurity": "No",
                                     "TotalCharges": 425.0}
    for f in r["top_factors"]:
        assert set(f) == {"feature", "impact"} and f["impact"] in ("increases", "decreases")
        assert not f["feature"].startswith(("cat__", "num__"))


def test_predict_is_deterministic():
    assert m.predict_churn(CUSTOMER) == m.predict_churn(dict(CUSTOMER))


@pytest.mark.parametrize("contract,tenure,prob,risk,pred", [
    ("Month-to-month", 5, 0.7, "High", "Churn"),
    ("Month-to-month", 30, 0.6, "Medium", "Churn"),
    ("One year", 30, 0.3, "Low", "No Churn"),
    ("Two year", 30, 0.1, "Low", "No Churn"),
])
def test_predict_mock_table_and_threshold_rules(contract, tenure, prob, risk, pred):
    r = m.predict_churn({**CUSTOMER, "Contract": contract, "tenure": tenure})
    assert (r["churn_probability"], r["risk_level"], r["prediction"]) == (prob, risk, pred)


def test_predict_does_not_modify_input():
    before = dict(CUSTOMER)
    m.predict_churn(CUSTOMER)
    assert CUSTOMER == before


def test_predict_missing_fields_lists_all():
    r = m.predict_churn({"tenure": 5})
    assert r["status"] == "error" and r["error_code"] == "MISSING_FIELDS"
    assert r["missing_fields"] == ["Contract", "MonthlyCharges", "InternetService", "PaymentMethod"]


@pytest.mark.parametrize("patch", [{"Contract": "Yearly"}, {"tenure": -5}, {"tenure": 73},
                                   {"MonthlyCharges": 0}, {"MonthlyCharges": "abc"},
                                   {"InternetService": "No", "TechSupport": "Yes"}])
def test_predict_invalid_input(patch):
    r = m.predict_churn({**CUSTOMER, **patch})
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


@pytest.mark.parametrize("bad", [None, "text", 5, [], ()])
def test_predict_features_not_a_dict(bad):
    r = m.predict_churn(bad)
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


# --------------------------------------------------- search_retention_docs
def test_docs_ok_shape():
    r = m.search_retention_docs("how to present an offer to the customer")
    assert r["status"] == "ok" and 1 <= len(r["results"]) <= 4
    for x in r["results"]:
        assert set(x) == {"text", "source", "score"} and 0 <= x["score"] <= 1
    scores = [x["score"] for x in r["results"]]
    assert scores == sorted(scores, reverse=True)


def test_docs_k_limits_results_and_is_deterministic():
    a = m.search_retention_docs("offer eligibility", k=2)
    assert len(a["results"]) <= 2
    assert a == m.search_retention_docs("offer eligibility", k=2)


def test_docs_no_match_is_ok_and_empty():
    assert m.search_retention_docs("zzzz qqqq") == {"status": "ok", "results": []}


@pytest.mark.parametrize("q", ["", "   ", None, 5, []])
def test_docs_invalid_query(q):
    r = m.search_retention_docs(q)
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


@pytest.mark.parametrize("k", [0, 9, -1, 2.5, "4", None, True])
def test_docs_invalid_k(k):
    r = m.search_retention_docs("offer", k)
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


def test_docs_mention_every_offer_and_segment_exactly():
    """Same idea as the project consistency test: names appear verbatim."""
    text = " ".join(d["text"] for d in m._MOCK_DOCS)
    for name in list(OFFERS) + SEGMENTS + PLANS:
        assert name in text


# ------------------------------------------------------------ query_graph
def test_graph_offers_for_segment_matches_rules():
    r = m.query_graph("offers_for_segment", "Month-to-Month Customers")
    assert r["status"] == "ok"
    assert [x["offer"] for x in r["results"]] == sorted(
        n for n, o in OFFERS.items() if "Month-to-Month Customers" in o["segments"])
    assert all(set(x) == {"offer", "eligibility"} for x in r["results"])


def test_graph_plans_for_segment_in_plan_order():
    r = m.query_graph("plans_for_segment", "Loyal Customers")
    assert r["results"] == [{"plan": p} for p in PLANS]


def test_graph_eligibility_for_offer():
    r = m.query_graph("eligibility_for_offer", "Autopay Discount")
    assert r["results"] == [{"condition": OFFERS["Autopay Discount"]["eligibility"]}]


def test_graph_offers_for_plan_premium_excludes_free_upgrade():
    r = m.query_graph("offers_for_plan", "Premium")
    assert "Free Plan Upgrade 1 Month" not in [x["offer"] for x in r["results"]]


def test_graph_name_is_case_insensitive_and_trimmed():
    assert m.query_graph("offers_for_plan", "  basic ") == m.query_graph("offers_for_plan", "Basic")


def test_graph_bad_type_and_name():
    r = m.query_graph("nope", "Basic")
    assert r["error_code"] == "INVALID_INPUT" and set(r["names_valid"]) == set(m.QUERY_TYPES)
    r = m.query_graph("offers_for_plan", "Gold")
    assert r["error_code"] == "NOT_FOUND" and r["names_valid"] == PLANS
    for bad in ("", "  ", None, 5):
        assert m.query_graph("offers_for_plan", bad)["error_code"] == "INVALID_INPUT"


def test_graph_down_switch(monkeypatch):
    monkeypatch.setenv("MOCK_GRAPH_DOWN", "true")
    r = m.query_graph("offers_for_plan", "Basic")
    assert r["status"] == "error" and r["error_code"] == "TOOL_ERROR"
    # validation errors still come first, like the real tool
    assert m.query_graph("offers_for_plan", "Gold")["error_code"] == "NOT_FOUND"


# ------------------------------------------------ TOOL_ERROR switch (all 3 tools)
@pytest.mark.parametrize("flag,call", [
    ("ml", lambda: m.predict_churn(CUSTOMER)),
    ("vector", lambda: m.search_retention_docs("offer")),
    ("graph", lambda: m.query_graph("offers_for_plan", "Basic")),
])
def test_tool_error_switch_per_tool(monkeypatch, flag, call):
    monkeypatch.setenv("MOCK_TOOLS_DOWN", flag)
    r = call()
    assert r["status"] == "error" and r["error_code"] == "TOOL_ERROR" and r["message"]


def test_tool_error_switch_only_affects_the_listed_tools(monkeypatch):
    monkeypatch.setenv("MOCK_TOOLS_DOWN", "ml, graph")
    assert m.predict_churn(CUSTOMER)["error_code"] == "TOOL_ERROR"
    assert m.query_graph("offers_for_plan", "Basic")["error_code"] == "TOOL_ERROR"
    assert m.search_retention_docs("offer")["status"] == "ok"


def test_tool_error_switch_all(monkeypatch):
    monkeypatch.setenv("MOCK_TOOLS_DOWN", "all")
    assert all(r["error_code"] == "TOOL_ERROR" for r in (
        m.predict_churn(CUSTOMER), m.search_retention_docs("offer"),
        m.query_graph("offers_for_plan", "Basic")))


def test_validation_errors_still_win_when_tools_are_down(monkeypatch):
    """Like the real tools: MISSING_FIELDS / INVALID_INPUT / NOT_FOUND come before TOOL_ERROR."""
    monkeypatch.setenv("MOCK_TOOLS_DOWN", "all")
    assert m.predict_churn({"tenure": 5})["error_code"] == "MISSING_FIELDS"
    assert m.predict_churn({**CUSTOMER, "Contract": "Yearly"})["error_code"] == "INVALID_INPUT"
    assert m.search_retention_docs("")["error_code"] == "INVALID_INPUT"
    assert m.query_graph("offers_for_plan", "Gold")["error_code"] == "NOT_FOUND"


def test_the_mock_can_produce_every_error_code_of_the_plan(monkeypatch):
    codes = {m.predict_churn({"tenure": 5})["error_code"],
             m.predict_churn({**CUSTOMER, "tenure": -5})["error_code"],
             m.query_graph("offers_for_plan", "Gold")["error_code"]}
    monkeypatch.setenv("MOCK_TOOLS_DOWN", "ml")
    codes.add(m.predict_churn(CUSTOMER)["error_code"])
    assert codes == {"MISSING_FIELDS", "INVALID_INPUT", "NOT_FOUND", "TOOL_ERROR"}
