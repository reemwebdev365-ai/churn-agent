"""Tests for query_graph (no LLM involved).
DB tests skip themselves if Neo4j is not running.
"""
import pytest

from shared.rules import SEGMENTS, PLANS, OFFERS
from src.tools.graph_tool import query_graph, QUERY_TYPES


def _neo4j_up():
    try:
        from scripts.setup_neo4j import get_driver
        with get_driver() as d:
            d.verify_connectivity()
        return True
    except Exception:
        return False


needs_db = pytest.mark.skipif(not _neo4j_up(), reason="Neo4j not running")


@pytest.fixture(scope="module")
def graph():
    from scripts import setup_neo4j
    setup_neo4j.main()


# ---------- No DB needed ----------
def test_invalid_query_type():
    r = query_graph("nope", "Basic")
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"
    assert set(r["names_valid"]) == set(QUERY_TYPES)


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_invalid_name(bad):
    r = query_graph("offers_for_plan", bad)
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


def test_not_found_returns_valid_names():
    r = query_graph("offers_for_segment", "Nobody")
    assert r["error_code"] == "NOT_FOUND"
    assert r["names_valid"] == SEGMENTS


def test_tool_error_when_db_down(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:1")
    r = query_graph("offers_for_plan", "Basic")
    assert r["status"] == "error" and r["error_code"] == "TOOL_ERROR"


# ---------- Need a running DB ----------
@needs_db
@pytest.mark.parametrize("seg", SEGMENTS)
def test_offers_for_segment(graph, seg):
    r = query_graph("offers_for_segment", seg)
    assert r["status"] == "ok"
    expected = {n for n, o in OFFERS.items() if seg in o["segments"]}
    assert {x["offer"] for x in r["results"]} == expected


@needs_db
@pytest.mark.parametrize("seg", SEGMENTS)
def test_plans_for_segment(graph, seg):
    r = query_graph("plans_for_segment", seg)
    expected = {p for o in OFFERS.values() if seg in o["segments"] for p in o["plans"]}
    assert {x["plan"] for x in r["results"]} == expected


@needs_db
@pytest.mark.parametrize("offer", list(OFFERS))
def test_eligibility_for_offer(graph, offer):
    r = query_graph("eligibility_for_offer", offer)
    assert r["results"] == [{"condition": OFFERS[offer]["eligibility"]}]


@needs_db
@pytest.mark.parametrize("plan", PLANS)
def test_offers_for_plan(graph, plan):
    r = query_graph("offers_for_plan", plan)
    expected = {n for n, o in OFFERS.items() if plan in o["plans"]}
    assert {x["offer"] for x in r["results"]} == expected


@needs_db
def test_case_insensitive(graph):
    r = query_graph("offers_for_plan", "  bAsIc ")
    assert r["status"] == "ok" and r["results"]