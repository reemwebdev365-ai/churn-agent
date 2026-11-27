"""src/tools/ml_tool.py - أداة توقع الـ churn (القسم 5.1 في الخطة).

predict_churn(features: dict) -> dict
- بترجّع دايماً dict فيه status = "ok" أو "error"، ومابترميش exception أبداً.
- كل الأسماء والقيم (الشرايح، الخطة، العروض، الأهلية) بتيجي من shared/rules.py.
"""
from pathlib import Path

import joblib
import pandas as pd

from shared.rules import (eligible_offers, get_plan, get_segments,
                          normalize_features, risk_level)

# المسار محسوب من مكان الملف عشان يشتغل من أي مكان (Agent / pytest / CLI)
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_model.joblib"

CHURN_THRESHOLD = 0.5  # قرار 1: prediction = Churn لو الاحتمال >= 0.5
_MODEL = None          # cache: نحمّل الموديل مرة واحدة بس


def _load_model():
    """بيحمّل الموديل أول مرة وبعدين يرجّعه من الـ cache."""
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"churn model not found at {MODEL_PATH}. "
                "Run: python -m scripts.train_model")
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


def _top_factors(model, row, n=3):
    """أعلى n عوامل مؤثرة على التوقع بالقيمة المطلقة.

    مساهمة كل عامل = coef × قيمته بعد التحويل (OneHot / Scale).
    increases = بتزوّد احتمال الـ churn، decreases = بتقلّله.
    العوامل اللي مساهمتها صفر (one-hot قيمته 0) بتتشال (قرار 3).
    """
    pre = model.named_steps["preprocess"]
    clf = model.named_steps["clf"]
    x = pre.transform(row)
    if hasattr(x, "toarray"):  # لو الناتج sparse نحوّله لـ dense
        x = x.toarray()
    contributions = clf.coef_[0] * x[0]
    # شيل البادئة num__ / cat__ (قرار 3): "cat__Contract_Month-to-month" -> "Contract_Month-to-month"
    names = [name.split("__", 1)[1] for name in pre.get_feature_names_out()]
    ranked = sorted(zip(names, contributions), key=lambda t: abs(t[1]), reverse=True)
    return [
        {"feature": name, "impact": "increases" if c > 0 else "decreases"}
        for name, c in ranked if c != 0
    ][:n]


def predict_churn(features):
    """توقع إن العميل هيسيب الخدمة ولا لأ. الشكل بالظبط زي القسم 5.1."""
    try:
        # 1) أول خطوة دايماً: normalize_features. لو error نرجّعه زي ما هو.
        f, assumed, err = normalize_features(features)
        if err:
            return {"status": "error", **err}

        # 2) نجهّز صف واحد بنفس أعمدة التدريب وبنفس الترتيب
        model = _load_model()
        columns = list(model.feature_names_in_)
        row = pd.DataFrame([{c: f[c] for c in columns}], columns=columns)

        # 3) الاحتمال (عمود 1 = احتمال Churn)
        p = float(model.predict_proba(row)[0, 1])

        return {
            "status": "ok",
            "prediction": "Churn" if p >= CHURN_THRESHOLD else "No Churn",
            "churn_probability": round(p, 2),
            "risk_level": risk_level(p),  # من الاحتمال قبل التقريب (قرار 2)
            "top_factors": _top_factors(model, row),
            "segments": get_segments(f),
            "plan": get_plan(f),
            "eligible_offers": eligible_offers(f),
            "assumed_defaults": assumed,
        }
    except FileNotFoundError as e:
        return {"status": "error", "error_code": "TOOL_ERROR", "message": str(e)}
    except Exception as e:  # أي حاجة مش متوقعة: مانرميش exception أبداً
        return {"status": "error", "error_code": "TOOL_ERROR",
                "message": f"{type(e).__name__}: {e}"}
