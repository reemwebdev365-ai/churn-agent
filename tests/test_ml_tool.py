"""tests/test_ml_tool.py - اختبارات predict_churn (من غير LLM).

التشغيل:  pytest tests/test_ml_tool.py -v
(لازم models/churn_model.joblib يكون موجود: python -m scripts.train_model)

ملاحظة: الاختبارات مابتعتمدش على رقم احتمال محدد لأن الموديل ممكن يتغير،
بتختبر الشكل والأنواع والحدود ورسايل الـ error بس.
الاختبارات الخاصة بقرار 6 محتاجة تعديل normalize_features في rules.py (ريم).
"""
import json

from shared.rules import (OFFERS, PLANS, SEGMENTS, eligible_offers, get_plan,
                          get_segments, normalize_features)
from src.tools import ml_tool
from src.tools.ml_tool import predict_churn

ERROR_CODES = {"INVALID_INPUT", "MISSING_FIELDS", "NOT_FOUND", "TOOL_ERROR"}
OK_KEYS = {"status", "prediction", "churn_probability", "risk_level", "top_factors",
           "segments", "plan", "eligible_offers", "assumed_defaults"}


def valid(**overrides):
    """مدخل سليم (الـ 5 الإجباريين بس). ممكن نغيّر أي قيمة بـ overrides."""
    data = {"tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 85.5,
            "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}
    data.update(overrides)
    return data


def assert_error(result, code):
    assert result["status"] == "error"
    assert result["error_code"] == code
    assert result["error_code"] in ERROR_CODES
    assert isinstance(result["message"], str) and result["message"]


# ---------- مدخل سليم ----------

def test_valid_input_shape_and_types():
    r = predict_churn(valid())
    assert r["status"] == "ok"
    assert set(r) == OK_KEYS
    assert r["prediction"] in ("Churn", "No Churn")
    assert isinstance(r["churn_probability"], float)
    assert 0.0 <= r["churn_probability"] <= 1.0
    assert r["risk_level"] in ("Low", "Medium", "High")
    assert isinstance(r["top_factors"], list)
    assert isinstance(r["segments"], list)
    assert isinstance(r["eligible_offers"], list)
    assert isinstance(r["assumed_defaults"], dict)


def test_prediction_consistent_with_probability():
    r = predict_churn(valid())
    if r["churn_probability"] > 0.5:
        assert r["prediction"] == "Churn"
    elif r["churn_probability"] < 0.5:
        assert r["prediction"] == "No Churn"


def test_probability_rounded_to_two_decimals():
    p = predict_churn(valid())["churn_probability"]
    assert p == round(p, 2)


def test_risk_level_matches_probability_away_from_boundaries():
    r = predict_churn(valid())
    p = r["churn_probability"]
    if p < 0.34:
        assert r["risk_level"] == "Low"
    elif 0.36 < p < 0.64:
        assert r["risk_level"] == "Medium"
    elif p > 0.66:
        assert r["risk_level"] == "High"


def test_top_factors_format():
    factors = predict_churn(valid())["top_factors"]
    assert 1 <= len(factors) <= 3
    for fct in factors:
        assert set(fct) == {"feature", "impact"}
        assert fct["impact"] in ("increases", "decreases")
        assert not fct["feature"].startswith(("num__", "cat__"))


def test_segments_plan_offers_come_from_rules():
    data = valid()
    r = predict_churn(data)
    assert set(r["segments"]) <= set(SEGMENTS)
    assert r["plan"] in PLANS
    assert set(r["eligible_offers"]) <= set(OFFERS)
    # القيم المتوقعة بتتحسب من shared/rules.py نفسه (ممنوع نكتب أسماء الشرايح
    # أو العروض بإيدينا - القسم 3 في الخطة)، فالأداة لازم تطابقه بالظبط.
    f, _, err = normalize_features(data)
    assert err is None
    assert r["segments"] == get_segments(f)
    assert r["plan"] == get_plan(f)
    assert r["eligible_offers"] == eligible_offers(f)


def test_customer_with_no_segment_gives_empty_list():
    r = predict_churn(valid(tenure=15, Contract="One year", MonthlyCharges=60))
    assert r["status"] == "ok"
    assert r["segments"] == []


def test_result_is_json_serializable():
    json.dumps(predict_churn(valid()))  # لو فيه numpy types هيرمي TypeError


def test_numbers_as_strings_are_accepted():
    r = predict_churn(valid(tenure="12", MonthlyCharges="60.5", TotalCharges="726"))
    assert r["status"] == "ok"


# ---------- بيانات ناقصة ----------

def test_missing_one_required_field():
    data = valid()
    del data["Contract"]
    r = predict_churn(data)
    assert_error(r, "MISSING_FIELDS")
    assert r["missing_fields"] == ["Contract"]


def test_missing_all_required_fields_reported_together():
    r = predict_churn({})
    assert_error(r, "MISSING_FIELDS")
    assert set(r["missing_fields"]) == {"tenure", "Contract", "MonthlyCharges",
                                        "InternetService", "PaymentMethod"}


def test_empty_string_counts_as_missing():
    r = predict_churn(valid(PaymentMethod=""))
    assert_error(r, "MISSING_FIELDS")
    assert r["missing_fields"] == ["PaymentMethod"]


# ---------- قيم غلط ----------

def test_invalid_values():
    bad_inputs = [
        valid(Contract="Yearly"),
        valid(tenure=-5),
        valid(tenure=73),
        valid(tenure="abc"),
        valid(MonthlyCharges=0),
        valid(MonthlyCharges=-10),
        valid(MonthlyCharges="expensive"),
        valid(InternetService="Wifi"),
        valid(PaymentMethod="Cash"),
        valid(TotalCharges="lots"),
    ]
    for data in bad_inputs:
        assert_error(predict_churn(data), "INVALID_INPUT")


def test_features_not_a_dict():
    for bad in (None, "text", [], [1, 2], 5, 3.5, True):
        assert_error(predict_churn(bad), "INVALID_INPUT")


# ---------- القيم الافتراضية (assumed_defaults) ----------

def test_defaults_with_internet():
    r = predict_churn(valid(tenure=10, MonthlyCharges=50))
    assert r["assumed_defaults"] == {"TechSupport": "No", "OnlineSecurity": "No",
                                     "TotalCharges": 500.0}


def test_defaults_without_internet():
    r = predict_churn(valid(InternetService="No", MonthlyCharges=20, tenure=10))
    assert r["assumed_defaults"]["TechSupport"] == "No internet service"
    assert r["assumed_defaults"]["OnlineSecurity"] == "No internet service"


def test_provided_optional_fields_are_not_in_assumed_defaults():
    r = predict_churn(valid(TechSupport="Yes", OnlineSecurity="No", TotalCharges=400))
    assert r["status"] == "ok"
    assert r["assumed_defaults"] == {}


# ---------- قرار 6: تناقض الإنترنت (محتاج تعديل rules.py) ----------

def test_internet_no_with_tech_support_yes_is_invalid():
    assert_error(predict_churn(valid(InternetService="No", TechSupport="Yes")),
                 "INVALID_INPUT")


def test_internet_exists_with_no_internet_service_value_is_invalid():
    assert_error(predict_churn(valid(TechSupport="No internet service")),
                 "INVALID_INPUT")


def test_internet_no_with_explicit_no_is_converted_and_recorded():
    r = predict_churn(valid(InternetService="No", TechSupport="No", MonthlyCharges=20))
    assert r["status"] == "ok"
    assert r["assumed_defaults"]["TechSupport"] == "No internet service"


# ---------- أخطاء الأداة (مابترميش exception) ----------

def test_model_file_missing_returns_tool_error(monkeypatch, tmp_path):
    monkeypatch.setattr(ml_tool, "MODEL_PATH", tmp_path / "does_not_exist.joblib")
    monkeypatch.setattr(ml_tool, "_MODEL", None)  # نتجاهل الـ cache
    r = predict_churn(valid())
    assert_error(r, "TOOL_ERROR")
    assert "train_model" in r["message"]


def test_corrupted_model_file_returns_tool_error(monkeypatch, tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("this is not a model")
    monkeypatch.setattr(ml_tool, "MODEL_PATH", bad)
    monkeypatch.setattr(ml_tool, "_MODEL", None)
    assert_error(predict_churn(valid()), "TOOL_ERROR")


def test_never_raises_on_weird_input():
    weird = [None, {}, [], "", 0, {"tenure": None}, {"tenure": [1]},
             valid(tenure=float("nan")), valid(MonthlyCharges=float("inf")),
             {"Contract": {"a": 1}}]
    for w in weird:
        r = predict_churn(w)
        assert r["status"] in ("ok", "error")
