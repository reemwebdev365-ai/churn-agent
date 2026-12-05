"""src/mock_tools.py - MOCK versions of the 3 tools (owner: Nada).

Section 7 of the team plan: with USE_MOCK=true, src/agent_tools.py imports these
functions instead of the real ones, until the real tools are integrated.

RULES FOR THIS FILE
- Same function names, same signatures, same output shapes and same error
  formats as the real tools (plan section 5):
    predict_churn(features)              <-> src/tools/ml_tool.py
    search_retention_docs(query, k=4)    <-> src/tools/vector_tool.py
    query_graph(query_type, name)        <-> src/tools/graph_tool.py
- NO business rules are invented here. Validation, segments, plan, eligible
  offers, risk level, names and eligibility texts ALL come from shared/rules.py.
- The only "fake" parts are clearly marked MOCK: the churn probability (a
  deterministic lookup table, NOT a trained model) and the policy documents
  (short fixed texts generated from shared/rules.py).
- Every function is deterministic (same input -> same output) and never raises:
  it returns {"status": "ok", ...} or {"status": "error", "error_code": ...}.
- Optional switches for demos/tests (read from .env / environment, no code change):
    MOCK_TOOLS_DOWN=ml,vector,graph   -> the listed tools answer TOOL_ERROR
                                         (use "all" for the three tools)
    MOCK_GRAPH_DOWN=true              -> same as MOCK_TOOLS_DOWN=graph (scenario 5)
  Validation errors (MISSING_FIELDS / INVALID_INPUT / NOT_FOUND) still come FIRST,
  exactly like the real tools, which only touch the model / DB / Chroma at the end.
"""
import os
import re

from shared.rules import (OFFERS, PLANS, SEGMENTS, eligible_offers, get_plan,
                          get_segments, normalize_features, risk_level)

CHURN_THRESHOLD = 0.5  # same decision as the real ML tool (plan section 5.1)
MIN_K, MAX_K = 1, 8    # same limits as the real vector tool (plan section 5.2)

# --------------------------------------------------------------------------
# MOCK probability: a fixed lookup table, NOT a model and NOT a business rule.
# It only exists so that the agent can be tested end-to-end (and so that a
# what-if on Contract gives a visibly different probability).
# --------------------------------------------------------------------------
_MOCK_BASE_PROBABILITY = {"Month-to-month": 0.60, "One year": 0.30, "Two year": 0.10}
_MOCK_NEW_CUSTOMER_BUMP = 0.10  # added when tenure < 12


def _error(code, message, **extra):
    return {"status": "error", "error_code": code, "message": message, **extra}


def _is_down(tool):
    """tool in {"ml", "vector", "graph"}: is this mock tool switched to 'unavailable'?"""
    flags = {t.strip().lower() for t in os.getenv("MOCK_TOOLS_DOWN", "").split(",") if t.strip()}
    if tool in flags or "all" in flags:
        return True
    return tool == "graph" and os.getenv("MOCK_GRAPH_DOWN", "false").lower() == "true"


# ==========================================================================
# 1) predict_churn  (mirror of src/tools/ml_tool.py, plan section 5.1)
# ==========================================================================
def _mock_probability(f):
    p = _MOCK_BASE_PROBABILITY[f["Contract"]]
    if f["tenure"] < 12:
        p += _MOCK_NEW_CUSTOMER_BUMP
    return round(p, 4)


def _mock_top_factors(f):
    """Deterministic MOCK factors, named like the real ones (no cat__/num__ prefix)."""
    return [
        {"feature": f"Contract_{f['Contract']}",
         "impact": "increases" if f["Contract"] == "Month-to-month" else "decreases"},
        {"feature": "tenure",
         "impact": "increases" if f["tenure"] < 12 else "decreases"},
        {"feature": "MonthlyCharges",
         "impact": "increases" if f["MonthlyCharges"] >= 80 else "decreases"},
    ]


def predict_churn(features):
    """MOCK churn prediction. Output shape == section 5.1 of the plan."""
    try:
        # Same first step as the real tool: normalize_features, return its error as is.
        f, assumed, err = normalize_features(features)
        if err:
            return {"status": "error", **err}

        if _is_down("ml"):  # like a missing model file in the real tool
            return _error("TOOL_ERROR", "churn model not available "
                                        "(mock ML tool is down: MOCK_TOOLS_DOWN=ml)")

        p = _mock_probability(f)
        return {
            "status": "ok",
            "prediction": "Churn" if p >= CHURN_THRESHOLD else "No Churn",
            "churn_probability": round(p, 2),
            "risk_level": risk_level(p),            # computed before rounding
            "top_factors": _mock_top_factors(f),
            "segments": get_segments(f),            # from shared/rules.py
            "plan": get_plan(f),                    # from shared/rules.py
            "eligible_offers": eligible_offers(f),  # from shared/rules.py
            "assumed_defaults": assumed,
        }
    except Exception as e:  # tool contract: never raise
        return _error("TOOL_ERROR", f"{type(e).__name__}: {e}")


# ==========================================================================
# 2) search_retention_docs  (mirror of src/tools/vector_tool.py, section 5.2)
# ==========================================================================
def _build_mock_docs():
    """Short MOCK documents. Names / segments / plans / eligibility texts are
    generated from shared/rules.py so they can never contradict the rules.
    Sources use the same file names as data/policies/ (offer_N.md follows the
    order of OFFERS)."""
    docs = []
    for i, (name, o) in enumerate(OFFERS.items(), start=1):
        docs.append({
            "source": f"offer_{i}.md",
            "text": (f"[MOCK] {name}. Retention offer. "
                     f"Target segments: {', '.join(o['segments'])}. "
                     f"Available on plans: {', '.join(o['plans'])}. "
                     f"Eligibility: {o['eligibility']}. "
                     f"Present this offer only to customers who meet the eligibility condition."),
        })
    docs.append({
        "source": "retention_strategies.md",
        "text": ("[MOCK] Retention strategies guide. Match the offer to the customer's "
                 "segment, plan and eligibility. Prefer the offer that addresses the main "
                 "churn factor of the customer, and never promise an offer the customer "
                 "is not eligible for."),
    })
    docs.append({
        "source": "customer_communication.md",
        "text": ("[MOCK] Customer communication guidelines. How to present an offer and "
                 "communicate with the customer: be polite and clear, explain the benefit "
                 "of the offer, state its eligibility condition, and let the customer "
                 "decide without pressure."),
    })
    docs.append({
        "source": "segment_policy.md",
        "text": ("[MOCK] Customer segments policy. Customer segments: "
                 + ", ".join(SEGMENTS)
                 + ". A customer can belong to several segments or to none; "
                   "when there is no segment, use the customer's plan "
                 + "(" + ", ".join(PLANS) + ")."),
    })
    return docs


_MOCK_DOCS = _build_mock_docs()
_STOPWORDS = {"a", "an", "the", "to", "of", "and", "or", "for", "in", "on", "is",
              "are", "how", "what", "do", "does", "i", "we", "with", "this", "that"}


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def search_retention_docs(query, k=4):
    """MOCK semantic search: deterministic keyword-overlap score in [0, 1].
    Output shape == section 5.2 of the plan."""
    # 1) validation: same rules and same messages as the real tool
    if not isinstance(query, str) or not query.strip():
        return _error("INVALID_INPUT", "query must be a non-empty string")
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_K <= k <= MAX_K:
        return _error("INVALID_INPUT", f"k must be an integer between {MIN_K} and {MAX_K}")

    try:
        if _is_down("vector"):  # like a missing Chroma DB in the real tool
            return _error("TOOL_ERROR", "vector search failed (mock vector DB is down: "
                                        "MOCK_TOOLS_DOWN=vector)")
        q_all = set(_tokens(query))
        q = {t for t in q_all if t not in _STOPWORDS} or q_all
        scored = []
        for d in _MOCK_DOCS:
            overlap = len(q & set(_tokens(d["text"])))
            if overlap:
                scored.append((round(overlap / len(q), 2), d))
        # best score first; ties broken by source name -> deterministic
        scored.sort(key=lambda s: (-s[0], s[1]["source"]))
        results = [{"text": d["text"], "source": d["source"], "score": score}
                   for score, d in scored[:k]]
        return {"status": "ok", "results": results}  # [] when nothing matches
    except Exception as e:
        return _error("TOOL_ERROR", f"mock vector search failed ({type(e).__name__})")


# ==========================================================================
# 3) query_graph  (mirror of src/tools/graph_tool.py, section 5.3)
# ==========================================================================
# Same valid names per query_type as the real tool (all from shared/rules.py).
QUERY_TYPES = {
    "offers_for_segment": SEGMENTS,
    "plans_for_segment": SEGMENTS,
    "eligibility_for_offer": list(OFFERS.keys()),
    "offers_for_plan": PLANS,
}


def _mock_graph_rows(query_type, canonical):
    """Answers computed from OFFERS = exactly what scripts/setup_neo4j.py loads
    into Neo4j (TARGETS / AVAILABLE_ON / REQUIRES)."""
    if query_type == "offers_for_segment":
        return [{"offer": n, "eligibility": o["eligibility"]}
                for n, o in sorted(OFFERS.items()) if canonical in o["segments"]]
    if query_type == "plans_for_segment":
        plans = {p for o in OFFERS.values() if canonical in o["segments"] for p in o["plans"]}
        return [{"plan": p} for p in sorted(plans, key=PLANS.index)]
    if query_type == "eligibility_for_offer":
        return [{"condition": OFFERS[canonical]["eligibility"]}]
    # offers_for_plan
    return [{"offer": n, "eligibility": o["eligibility"]}
            for n, o in sorted(OFFERS.items()) if canonical in o["plans"]]


def query_graph(query_type, name):
    """MOCK graph query. Output shape and errors == section 5.3 of the plan."""
    try:
        if not isinstance(query_type, str) or query_type.strip() not in QUERY_TYPES:
            return _error("INVALID_INPUT", "query_type must be one of the valid types",
                          names_valid=list(QUERY_TYPES.keys()))
        query_type = query_type.strip()
        valid_names = QUERY_TYPES[query_type]

        if not isinstance(name, str) or not name.strip():
            return _error("INVALID_INPUT", "name must be a non-empty string",
                          names_valid=valid_names)

        wanted = name.strip().lower()  # case-insensitive match, like toLower() in Cypher
        canonical = next((n for n in valid_names if n.lower() == wanted), None)
        if canonical is None:
            return _error("NOT_FOUND", f"'{name.strip()}' not found for {query_type}",
                          names_valid=valid_names)

        # Demo/test switch: simulate "Neo4j is down" (after validation, like the real tool,
        # which only touches the database at the very end).
        if _is_down("graph"):
            return _error("TOOL_ERROR",
                          "graph database error: ServiceUnavailable: mock Neo4j is down "
                          "(MOCK_TOOLS_DOWN=graph)")

        return {"status": "ok", "results": _mock_graph_rows(query_type, canonical)}
    except Exception as e:
        return _error("TOOL_ERROR", f"graph database error: {type(e).__name__}: {e}")
