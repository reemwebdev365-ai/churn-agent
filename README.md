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

# Telecom Customer Churn & Retention Agent

An AI-powered retention assistant built with **LangGraph** that predicts telecom customer churn, queries business eligibility rules from a **Neo4j** knowledge graph, retrieves retention offer details and communication guidelines from **ChromaDB**, and recommends tailored retention actions in English and Arabic.

# Telecom Customer Churn & Retention Agent

An AI-powered retention assistant built with **LangGraph** that predicts telecom customer churn, queries business eligibility rules from a **Neo4j** knowledge graph, retrieves retention offer details and communication guidelines from **ChromaDB**, and recommends tailored retention actions in English and Arabic.

## System Architecture

```text
User Query (CLI)
      │
      ▼
┌───────────────────────────────────────────────────────┐
│              LangGraph Agent Loop (<= 5 iters)        │
│   START ──► node_llm ──(tool_call)──► node_tool       │
│                │                          │           │
│                └──(ask_user / final)──► END           │
└───────┬─────────────────────┬──────────────────┬──────┘
        │                     │                  │
        ▼                     ▼                  ▼
  predict_churn          query_graph     search_retention_docs
 (ML Classifier)        (Neo4j Graph)     (ChromaDB RAG)
```

### Core Tools
1. **`predict_churn` (ML Model):** Predicts churn probability, risk level (`Low` / `Medium` / `High`), customer segments, plan tier, and top risk factors. Supports follow-up *what-if* simulations within the same session.
2. **`query_graph` (Neo4j Knowledge Graph):** Retrieves plan-specific offers, eligibility conditions, and customer segment relationships.
3. **`search_retention_docs` (ChromaDB Vector Search):** Searches retention strategy policies, offer descriptions, and customer communication guidelines (`SentenceTransformers` embeddings).

---

## Setup & Installation

1. **Create and activate the virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Build artifacts (if running from scratch):**
   ```bash
   python -m scripts.train_model
   python -m scripts.build_vector_db
   python -m scripts.setup_neo4j
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your credentials:
   ```bash
   copy .env.example .env
   ```

---

## Running Modes

### Mode A: Online Mode (Groq — Recommended when internet is available)
In `.env`:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_actual_groq_key
LLM_MODEL=openai/gpt-oss-120b
USE_MOCK=false
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password
```

### Mode B: Offline Demo Mode (Ollama — Zero internet required)
1. Ensure **Ollama** is running locally and pull the model once:
   ```bash
   ollama pull qwen2.5:7b
   ```
2. Ensure **Neo4j Desktop** database instance is started (`RUNNING`).
3. In `.env`:
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen2.5:7b
   USE_MOCK=false
   NEO4J_URI=bolt://127.0.0.1:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your_neo4j_password
   ```

---

## Usage

### Start the Interactive CLI
```bash
python -m src.main
```

### Example Prompts
- **Full Churn & Offer Analysis:**
  > `Customer: tenure 5 months, Month-to-month contract, 85 monthly charges, Fiber optic, Electronic check. Will they churn and what offer do you recommend?`
- **What-If Simulation (follow-up in same session):**
  > `What if this customer had a Two year contract instead?`
- **Arabic Support:**
  > `عميل مدته 5 شهور، عقده شهري، فاتورته 85، الإنترنت Fiber optic، وبيدفع Electronic check. هل هيسيب الشركة وإيه العرض المناسب؟`
- **Retention Communication Policy:**
  > `How should I talk to a customer when I present a retention offer?`

### Run Automated Tests
```bash
python -m pytest -q
```