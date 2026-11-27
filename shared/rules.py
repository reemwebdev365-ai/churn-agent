"""shared/rules.py - مصدر الحقيقة الوحيد للمشروع.
أي تعديل هنا لازم يتم بالاتفاق مع كل الفريق، وبعدها كل أجزاء المشروع تتحدث."""

SEGMENTS = ["New Customers", "Loyal Customers",
            "High-Spend Customers", "Month-to-Month Customers"]
PLANS = ["Basic", "Standard", "Premium"]

ALLOWED = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
}
REQUIRED = ["tenure", "Contract", "MonthlyCharges", "InternetService", "PaymentMethod"]
NON_AUTOPAY = ["Electronic check", "Mailed check"]


def risk_level(p):
    if p < 0.35:
        return "Low"
    if p <= 0.65:
        return "Medium"
    return "High"


def _err(code, msg, **extra):
    return None, {}, {"error_code": code, "message": msg, **extra}


def normalize_features(raw):
    """returns (features, assumed_defaults, error_or_None)"""
    if not isinstance(raw, dict):
        return _err("INVALID_INPUT", "features must be a dict")
    f = dict(raw)
    missing = [k for k in REQUIRED if f.get(k) in (None, "")]
    if missing:
        return _err("MISSING_FIELDS", "missing required fields", missing_fields=missing)
    try:
        f["tenure"] = int(f["tenure"])
        f["MonthlyCharges"] = float(f["MonthlyCharges"])
    except (TypeError, ValueError):
        return _err("INVALID_INPUT", "tenure and MonthlyCharges must be numbers")
    if not 0 <= f["tenure"] <= 72 or f["MonthlyCharges"] <= 0:
        return _err("INVALID_INPUT", "tenure must be 0-72 and MonthlyCharges > 0")
    assumed = {}
    no_net = f["InternetService"] == "No"
    for k in ("TechSupport", "OnlineSecurity"):
        if f.get(k) in (None, ""):
            f[k] = "No internet service" if no_net else "No"
            assumed[k] = f[k]
    if f.get("TotalCharges") in (None, ""):
        f["TotalCharges"] = round(f["tenure"] * f["MonthlyCharges"], 2)
        assumed["TotalCharges"] = f["TotalCharges"]
    else:
        try:
            f["TotalCharges"] = float(f["TotalCharges"])
        except (TypeError, ValueError):
            return _err("INVALID_INPUT", "TotalCharges must be a number")
    for k, allowed in ALLOWED.items():
        if f[k] not in allowed:
            return _err("INVALID_INPUT", f"{k} must be one of {allowed}")
    # اتساق TechSupport / OnlineSecurity مع InternetService
    for k in ("TechSupport", "OnlineSecurity"):
        if no_net and f[k] == "No":
            f[k] = "No internet service"
            assumed[k] = f[k]
        if (no_net and f[k] != "No internet service") or \
           (not no_net and f[k] == "No internet service"):
            return _err("INVALID_INPUT",
                        f"{k}={f[k]} is inconsistent with InternetService={f['InternetService']}")
    return f, assumed, None


def get_segments(f):
    s = []
    if f["tenure"] < 12:
        s.append("New Customers")
    if f["tenure"] >= 24:
        s.append("Loyal Customers")
    if f["MonthlyCharges"] >= 80:
        s.append("High-Spend Customers")
    if f["Contract"] == "Month-to-month":
        s.append("Month-to-Month Customers")
    return s  # ممكن تكون فاضية


def get_plan(f):
    m = f["MonthlyCharges"]
    return "Basic" if m < 40 else ("Standard" if m < 80 else "Premium")


OFFERS = {
    "12-Month Loyalty Discount": {
        "segments": ["Month-to-Month Customers", "New Customers"],
        "plans": ["Basic", "Standard", "Premium"],
        "eligibility": "Contract is Month-to-month",
        "check": lambda f: f["Contract"] == "Month-to-month"},
    "Free Tech Support 3 Months": {
        "segments": ["New Customers", "High-Spend Customers", "Month-to-Month Customers"],
        "plans": ["Basic", "Standard", "Premium"],
        "eligibility": "Has internet service and does not have TechSupport",
        "check": lambda f: f["InternetService"] != "No" and f["TechSupport"] == "No"},
    "Autopay Discount": {
        "segments": ["New Customers", "Month-to-Month Customers", "High-Spend Customers"],
        "plans": ["Basic", "Standard", "Premium"],
        "eligibility": "Pays by Electronic check or Mailed check (not automatic)",
        "check": lambda f: f["PaymentMethod"] in NON_AUTOPAY},
    "Free Plan Upgrade 1 Month": {
        "segments": ["Loyal Customers", "Month-to-Month Customers"],
        "plans": ["Basic", "Standard"],
        "eligibility": "tenure is 12 months or more",
        "check": lambda f: f["tenure"] >= 12},
    "Loyalty Cashback": {
        "segments": ["Loyal Customers", "High-Spend Customers"],
        "plans": ["Basic", "Standard", "Premium"],
        "eligibility": "Belongs to Loyal Customers (tenure 24+ months)",
        "check": lambda f: f["tenure"] >= 24},
}


def eligible_offers(f):
    plan = get_plan(f)
    return [n for n, o in OFFERS.items() if o["check"](f) and plan in o["plans"]]
