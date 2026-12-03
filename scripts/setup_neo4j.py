"""Build the graph from shared/rules.py - owner: Yustina 2. See project.docx (section 10)."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from shared.rules import SEGMENTS, PLANS, OFFERS

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

LABELS = ["Segment", "Plan", "Offer", "Condition"]


def get_driver():
    uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "churn_password")
    return GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5)


def create_constraints(tx):
    for label in LABELS:
        tx.run(
            f"CREATE CONSTRAINT {label.lower()}_name IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.name IS UNIQUE"
        )


def clear_project_nodes(tx):
    tx.run(
        "MATCH (n) WHERE n:Segment OR n:Plan OR n:Offer OR n:Condition "
        "DETACH DELETE n"
    )


def build_graph(tx):
    for name in SEGMENTS:
        tx.run("MERGE (:Segment {name: $name})", name=name)
    for name in PLANS:
        tx.run("MERGE (:Plan {name: $name})", name=name)

    for offer_name, o in OFFERS.items():
        tx.run("MERGE (:Offer {name: $name})", name=offer_name)
        tx.run(
            "MERGE (c:Condition {name: $cond})",
            cond=o["eligibility"],
        )
        tx.run(
            "MATCH (o:Offer {name: $offer}), (c:Condition {name: $cond}) "
            "MERGE (o)-[:REQUIRES]->(c)",
            offer=offer_name, cond=o["eligibility"],
        )
        for seg in o["segments"]:
            tx.run(
                "MATCH (o:Offer {name: $offer}), (s:Segment {name: $seg}) "
                "MERGE (o)-[:TARGETS]->(s)",
                offer=offer_name, seg=seg,
            )
        for plan in o["plans"]:
            tx.run(
                "MATCH (o:Offer {name: $offer}), (p:Plan {name: $plan}) "
                "MERGE (o)-[:AVAILABLE_ON]->(p)",
                offer=offer_name, plan=plan,
            )


def summary(tx):
    nodes = {
        label: tx.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
        for label in LABELS
    }
    rels = {
        rel: tx.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c").single()["c"]
        for rel in ("TARGETS", "AVAILABLE_ON", "REQUIRES")
    }
    return nodes, rels


def main():
    try:
        driver = get_driver()
        with driver:
            driver.verify_connectivity()
            with driver.session() as session:
                session.execute_write(create_constraints)
                session.execute_write(clear_project_nodes)
                session.execute_write(build_graph)
                nodes, rels = session.execute_read(summary)
    except Exception as e:
        print(f"Neo4j setup failed: {e}")
        print("Make sure Neo4j is running (Docker or Aura) and that .env is correct.")
        sys.exit(1)

    print("Graph built OK")
    print("Nodes:", nodes)
    print("Relationships:", rels)


if __name__ == "__main__":
    main()