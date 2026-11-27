import pytest
from shared.rules import (
    normalize_features, get_segments, get_plan, eligible_offers,
    risk_level, OFFERS, SEGMENTS, PLANS,
)

BASE = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85,
        "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}


def ok(**over):
    f, assumed, err = normalize_features({**BASE, **over})
    assert err is None, err
    return f, assumed


def err_of(raw):
    f, _, e = normalize_features(raw)
    assert f is None
    return e


def test_defaults_are_filled_and_reported():
    f, assumed = ok()
    assert f["TechSupport"] == "No" and f["OnlineSecurity"] == "No"
    assert f["TotalCharges"] == 425.0
    assert set(assumed) == {"TechSupport", "OnlineSecurity", "TotalCharges"}


def test_missing_required_fields():
    e = err_of({"tenure": 3})
    assert e["error_code"] == "MISSING_FIELDS"
    assert "Contract" in e["missing_fields"]


@pytest.mark.parametrize("raw", [None, [], "x", 5])
def test_non_dict_input(raw):
    assert err_of(raw)["error_code"] == "INVALID_INPUT"


@pytest.mark.parametrize("over", [
    {"tenure": -5}, {"tenure": 100}, {"tenure": "abc"},
    {"MonthlyCharges": 0}, {"MonthlyCharges": "x"},
    {"Contract": "Yearly"}, {"InternetService": "Cable"},
    {"PaymentMethod": "Cash"}, {"TotalCharges": "abc"},
])
def test_invalid_values(over):
    assert err_of({**BASE, **over})["error_code"] == "INVALID_INPUT"


def test_no_internet_normalizes_no_to_no_internet_service():
    f, assumed = ok(InternetService="No", MonthlyCharges=20, TechSupport="No")
    assert f["TechSupport"] == "No internet service"
    assert assumed["TechSupport"] == "No internet service"


def test_inconsistent_internet_and_support():
    assert err_of({**BASE, "InternetService": "No", "TechSupport": "Yes"})["error_code"] == "INVALID_INPUT"
    assert err_of({**BASE, "TechSupport": "No internet service"})["error_code"] == "INVALID_INPUT"


@pytest.mark.parametrize("p,expected", [
    (0.0, "Low"), (0.34, "Low"), (0.35, "Medium"), (0.65, "Medium"), (0.66, "High"), (1.0, "High"),
])
def test_risk_level_boundaries(p, expected):
    assert risk_level(p) == expected


@pytest.mark.parametrize("m,plan", [(39.99, "Basic"), (40, "Standard"), (79.99, "Standard"), (80, "Premium")])
def test_plan_boundaries(m, plan):
    f, _ = ok(MonthlyCharges=m)
    assert get_plan(f) == plan


def test_segments_boundaries():
    assert "New Customers" in get_segments(ok(tenure=11)[0])
    assert "New Customers" not in get_segments(ok(tenure=12)[0])
    assert "Loyal Customers" not in get_segments(ok(tenure=23)[0])
    assert "Loyal Customers" in get_segments(ok(tenure=24)[0])
    assert "High-Spend Customers" in get_segments(ok(MonthlyCharges=80)[0])


def test_segments_can_be_empty():
    f, _ = ok(tenure=18, Contract="One year", MonthlyCharges=50)
    assert get_segments(f) == []


def test_eligible_offers_example():
    f, _ = ok()
    assert eligible_offers(f) == ["12-Month Loyalty Discount", "Free Tech Support 3 Months", "Autopay Discount"]


def test_upgrade_not_offered_on_premium():
    f, _ = ok(tenure=30, MonthlyCharges=90)
    assert "Free Plan Upgrade 1 Month" not in eligible_offers(f)


def test_offers_reference_known_segments_and_plans():
    for name, o in OFFERS.items():
        assert set(o["segments"]) <= set(SEGMENTS), name
        assert set(o["plans"]) <= set(PLANS), name
