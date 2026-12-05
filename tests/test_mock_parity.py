"""Mock tools vs REAL tools: same output shapes and same error formats (owner: Nada).

Only the cases that need no database run here: the ML model file is committed in
the repo, and every validation error is produced before Chroma/Neo4j are touched.
"""
import pytest

from src import mock_tools as mock

CUSTOMERS = [
    {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
     "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"},
    {"tenure": 30, "Contract": "Two year", "MonthlyCharges": 25.5, "InternetService": "No",
     "PaymentMethod": "Credit card (automatic)"},
    {"tenure": 14, "Contract": "One year", "MonthlyCharges": 55, "InternetService": "DSL",
     "PaymentMethod": "Mailed check", "TechSupport": "Yes", "OnlineSecurity": "No",
     "TotalCharges": 770},
]

BAD_FEATURES = [None, "x", {}, {"tenure": 5}, {**CUSTOMERS[0], "Contract": "Yearly"},
                {**CUSTOMERS[0], "tenure": -5}, {**CUSTOMERS[0], "MonthlyCharges": 0},
                {**CUSTOMERS[0], "InternetService": "No", "TechSupport": "Yes"}]


@pytest.fixture(scope="module")
def real_ml():
    return pytest.importorskip("src.tools.ml_tool")


@pytest.mark.parametrize("c", CUSTOMERS)
def test_ml_ok_same_shape_and_rule_fields(real_ml, c):
    r, m = real_ml.predict_churn(dict(c)), mock.predict_churn(dict(c))
    assert r["status"] == m["status"] == "ok"
    assert set(r) == set(m)
    for key in ("segments", "plan", "eligible_offers", "assumed_defaults"):
        assert r[key] == m[key], key          # all derived from shared/rules.py
    assert isinstance(m["churn_probability"], float) and isinstance(r["churn_probability"], float)
    assert set(m["top_factors"][0]) == set(r["top_factors"][0])


@pytest.mark.parametrize("bad", BAD_FEATURES)
def test_ml_errors_are_identical(real_ml, bad):
    assert real_ml.predict_churn(bad) == mock.predict_churn(bad)


@pytest.mark.parametrize("args", [("", 4), ("   ", 4), (None, 4), ("offer", 0), ("offer", 9),
                                  ("offer", 2.5), ("offer", True)])
def test_vector_validation_errors_are_identical(args):
    real = pytest.importorskip("src.tools.vector_tool")
    assert real.search_retention_docs(*args) == mock.search_retention_docs(*args)


@pytest.mark.parametrize("args", [("nope", "Basic"), ("offers_for_plan", "Gold"),
                                  ("offers_for_plan", ""), ("offers_for_plan", None),
                                  ("offers_for_segment", "Nobody"), (5, "Basic"),
                                  ("eligibility_for_offer", "Free Lunch")])
def test_graph_validation_errors_are_identical(args):
    real = pytest.importorskip("src.tools.graph_tool")  # needs the neo4j package only
    assert real.query_graph(*args) == mock.query_graph(*args)


def test_graph_query_types_and_valid_names_are_identical():
    real = pytest.importorskip("src.tools.graph_tool")
    assert real.QUERY_TYPES == mock.QUERY_TYPES
