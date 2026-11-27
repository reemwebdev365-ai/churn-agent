# Customer Churn Retention Agent

LangGraph agent with three tools: ML (churn prediction), ChromaDB (retention docs), Neo4j (segments/offers graph).
The single source of truth for segments, plans, offers and allowed values is `shared/rules.py`.

## Setup (TODO: Reem completes before delivery)
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `cp .env.example .env` and fill in `GROQ_API_KEY`
4. Download Telco Customer Churn from Kaggle to `data/telco.csv`
5. `docker compose up -d` (Neo4j)

## Build artifacts
- `python -m scripts.train_model`
- `python -m scripts.build_vector_db`
- `python -m scripts.setup_neo4j`

## Run
- `python -m src.main`

## Test
- `pytest`
