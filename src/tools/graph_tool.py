"""query_graph - owner: Yustina 2. See project.docx section 5.
Must never raise: always return {"status": "ok", ...} or {"status": "error", "error_code": ..., "message": ...}."""
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from shared.rules import SEGMENTS, PLANS, OFFERS

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

QUERY_TYPES = {
    "offers_for_segment": SEGMENTS,
    "plans_for_segment": SEGMENTS,
    "eligibility_for_offer": list(OFFERS.keys()),
    "offers_for_plan": PLANS,
}

CYPHER = {
    "offers_for_segment": (
        "MATCH (o:Offer)-[:TARGETS]->(s:Segment) "
        "WHERE toLower(s.name) = toLower($name) "
        "OPTIONAL MATCH (o)-[:REQUIRES]->(c:Condition) "
        "RETURN o.name AS offer, c.name AS eligibility ORDER BY offer"
    ),
    "plans_for_segment": (
        "MATCH (s:Segment)<-[:TARGETS]-(o:Offer)-[:AVAILABLE_ON]->(p:Plan) "
        "WHERE toLower(s.name) = toLower($name) "
        "RETURN DISTINCT p.name AS plan"
    ),
    "eligibility_for_offer": (
        "MATCH (o:Offer)-[:REQUIRES]->(c:Condition) "
        "WHERE toLower(o.name) = toLower($name) "
        "RETURN c.name AS condition"
    ),
    "offers_for_plan": (
        "MATCH (o:Offer)-[:AVAILABLE_ON]->(p:Plan) "
        "WHERE toLower(p.name) = toLower($name) "
        "OPTIONAL MATCH (o)-[:REQUIRES]->(c:Condition) "
        "RETURN o.name AS offer, c.name AS eligibility ORDER BY offer"
    ),
}


def _error(code, message, **extra):
    return {"status": "error", "error_code": code, "message": message, **extra}


def _run_query(cypher, name):
    uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "churn_password")
    driver = GraphDatabase.driver(
        uri,
        auth=(user, password),
        connection_timeout=3,
        connection_acquisition_timeout=5,
        max_transaction_retry_time=2,
    )
    try:
        with driver.session() as session:
            return session.execute_read(
                lambda tx: [r.data() for r in tx.run(cypher, name=name)]
            )
    finally:
        driver.close()


def query_graph(query_type: str, name: str) -> dict:
    try:
        if not isinstance(query_type, str) or query_type.strip() not in QUERY_TYPES:
            return _error(
                "INVALID_INPUT",
                "query_type must be one of the valid types",
                names_valid=list(QUERY_TYPES.keys()),
            )
        query_type = query_type.strip()
        valid_names = QUERY_TYPES[query_type]

        if not isinstance(name, str) or not name.strip():
            return _error(
                "INVALID_INPUT",
                "name must be a non-empty string",
                names_valid=valid_names,
            )

        wanted = name.strip().lower()
        canonical = next((n for n in valid_names if n.lower() == wanted), None)
        if canonical is None:
            return _error(
                "NOT_FOUND",
                f"'{name.strip()}' not found for {query_type}",
                names_valid=valid_names,
            )

        rows = _run_query(CYPHER[query_type], canonical)
        if query_type == "plans_for_segment":
            rows.sort(key=lambda r: PLANS.index(r["plan"]))
        return {"status": "ok", "results": rows}

    except Exception as e:  
        return _error("TOOL_ERROR", f"graph database error: {type(e).__name__}: {e}")