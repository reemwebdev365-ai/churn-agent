# Telecom Customer Churn & Retention Agent

An LLM-powered agent built with **LangGraph** that decides on its own which of three independent tools to call, checks their results and gives a grounded answer (English or Arabic):

| Tool | Technology | What it does |
|---|---|---|
| `predict_churn` | scikit-learn model (`models/churn_model.joblib`) | churn probability, risk level, top factors, segments, plan, eligible offers |
| `search_retention_docs` | ChromaDB + SentenceTransformers | semantic search over the retention policy documents in `data/policies/` |
| `query_graph` | Neo4j | segments, plans, offers and their eligibility conditions |

Model accuracy is not the goal of the project; the agent behaviour is.

![Architecture](docs/architecture.png)

## How the agent works

- **State:** `messages`, `iteration`, `tool_results` (+ failed calls, remembered customer features for what-if questions).
- **Nodes:** `node_llm` (one LLM call = one iteration, chooses `tool_call` / `ask_user` / `final_answer`) and `node_tool` (runs the tools, never crashes).
- **Conditional edge:** continue to `node_tool`, or stop.
- **Limit:** at most **5 iterations**; the 5th is always a final answer without tools that reports what was found and what is still unresolved.
- **Missing input:** if a required field is missing (`tenure`, `Contract`, `MonthlyCharges`, `InternetService`, `PaymentMethod`) the agent asks for all of them in one question and does not call `predict_churn`.
- **Errors:** invalid input or a failing tool returns a structured error; the agent never repeats the same failing call and reports what it could not retrieve.
- **Grounding:** probabilities, offers and conditions are taken only from tool results. Out-of-scope questions get a polite refusal.
- **Logging:** every iteration (action, tool name, tool input, tool output) is written to `logs/agent_<timestamp>.jsonl` by `src/logger.py` and printed to the console.

## Project structure

```
src/agent_graph.py    LangGraph agent (state, nodes, routing, guards)
src/agent_tools.py    the 3 tools wrapped for the agent (USE_MOCK switch)
src/tools/            real tools: ml_tool.py, vector_tool.py, graph_tool.py
src/mock_tools.py     mock tools used by the unit tests
src/prompts.py        system prompt
src/logger.py         iteration logger        src/main.py   interactive CLI
shared/rules.py       single source of truth: segments, plans, offers, allowed values
scripts/              train_model.py, build_vector_db.py, setup_neo4j.py
data/policies/        retention policy documents (input of ChromaDB)
models/               saved model          chroma_db/   vector store (built by script)
tests/                unit + integration tests     test_logs/   logs of the test scenarios
```

## Setup (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

Then edit `.env` (see the two modes below). Never commit `.env`.

**Build the artifacts** (the trained model is already in `models/`; `chroma_db/` and the graph must be built once):

```bat
python -m scripts.build_vector_db
python -m scripts.setup_neo4j
```

Optional: retrain the model with `python -m scripts.train_model` (needs the Kaggle *Telco Customer Churn* CSV saved as `data/telco.csv`).

**Neo4j:** start a local database in **Neo4j Desktop** (status `RUNNING`) with the user/password from `.env`, or run `docker compose up -d`. Default bolt address: `bolt://127.0.0.1:7687`.

## Running modes (`.env`)

**Online (Groq):**
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
LLM_MODEL=openai/gpt-oss-120b
USE_MOCK=false
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

**Offline demo (Ollama, no internet):** install Ollama, run `ollama pull qwen2.5:7b` once, start Neo4j, then:
```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:7b
USE_MOCK=false
```
Small local models are unreliable at choosing tools, so in this mode the code runs the tools in a fixed order after the first step (`predict_churn` -> `query_graph` -> `search_retention_docs`) and the local model only writes the recommendation. Facts (probability, factors, offers, conditions) are printed by code straight from the tool results. Set `OLLAMA_GUIDED=0` to turn this off.

`USE_MOCK=true` replaces the three tools with mocks (used by the tests, no database needed).

## Run

```bat
python -m src.main
```
Commands inside the CLI: `new` = new customer session, `exit` = quit.

Example prompts:
- `Customer: tenure 5 months, Month-to-month contract, 85 monthly charges, Fiber optic, Electronic check. Will they churn and what offer do you recommend?`
- `What if this customer had a Two year contract instead?` (same session)
- `عميل مدته 5 شهور، عقده شهري، فاتورته 85، الإنترنت Fiber optic، وبيدفع Electronic check. هل هيسيب الشركة وإيه العرض المناسب؟`
- `How should I talk to a customer when I present a retention offer?` (policy only, no customer data)

## Tests

```bat
python -m pytest -q
```
The tests cover each tool independently (`test_ml_tool.py`, `test_vector_tool.py`, `test_graph_tool.py`) and the agent with a scripted fake LLM (`test_agent_graph.py`, `test_agent_real_tools.py`, ...). Logs of the agent scenarios are in `test_logs/`.
