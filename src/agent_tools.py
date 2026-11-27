"""LangChain @tool wrappers for the 3 tools (+ USE_MOCK switch) - owner: Reem. See project.docx (sections 5 and 7)."""
"""LangChain @tool wrappers for the 3 tools (+ USE_MOCK switch) - owner: Reem."""
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()
USE_MOCK = os.getenv("USE_MOCK", "true").lower() == "true"

if USE_MOCK:
    from src.mock_tools import predict_churn as _predict_churn
    from src.mock_tools import search_retention_docs as _search_docs
    from src.mock_tools import query_graph as _query_graph
else:
    from src.tools.ml_tool import predict_churn as _predict_churn
    from src.tools.vector_tool import search_retention_docs as _search_docs
    from src.tools.graph_tool import query_graph as _query_graph


@tool
def predict_churn(features: dict) -> dict:
    """Predict whether a customer will churn. Returns churn probability, risk level,
    top factors, customer segments, plan, and eligible offers.
    Required keys: tenure (0-72), Contract (Month-to-month / One year / Two year),
    MonthlyCharges (> 0), InternetService (DSL / Fiber optic / No),
    PaymentMethod (Electronic check / Mailed check / Bank transfer (automatic) /
    Credit card (automatic)).
    Optional keys: TotalCharges, TechSupport, OnlineSecurity (Yes / No / No internet service).
    Do NOT call this until all required keys are known; ask the user instead."""
    return _predict_churn(features)


@tool
def search_retention_docs(query: str, k: int = 4) -> dict:
    """Semantic search over retention policy documents (how to present an offer,
    how to communicate with the customer, segment policies).
    query: non-empty text. k: number of passages, between 1 and 8."""
    return _search_docs(query, k)


@tool
def query_graph(
    query_type: Literal["offers_for_segment", "plans_for_segment",
                        "eligibility_for_offer", "offers_for_plan"],
    name: str,
) -> dict:
    """Query the knowledge graph of segments, plans, offers and eligibility conditions.
    offers_for_segment: name = segment name -> offers targeting it.
    plans_for_segment: name = segment name -> plans its offers are available on.
    eligibility_for_offer: name = offer name -> its eligibility conditions.
    offers_for_plan: name = plan name -> offers available on it."""
    return _query_graph(query_type, name)


ALL_TOOLS = [predict_churn, search_retention_docs, query_graph]