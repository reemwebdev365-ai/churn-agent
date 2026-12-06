# Customer Churn Retention Agent — HTML/CSS/JS Web UI

This is a frontend add-on for the existing repository. It keeps `src/agent_graph.py` and all ML, ChromaDB, Neo4j, LangGraph and prompt logic unchanged.

## Install into the project

Copy `web_ui/`, `requirements-ui.txt`, and `run_web_ui.bat` into the root of your existing `churn-agent` repository (the folder containing `src/`).

## Run on Windows

Activate your project's virtual environment, then run:

```bash
python -m pip install -r requirements-ui.txt
python -m flask --app web_ui.app run --debug
```

Open `http://127.0.0.1:5000`.

## Integration

The backend imports the existing public API:

```python
from src.agent_graph import new_session, run_agent
```

`run_agent(message, agent_session)` is called once per submitted message. The agent session is kept server-side so LangChain message objects are not serialized into browser storage. Existing `.env`, model, vector store and Neo4j setup remain as described in the project's main README.

## Notes

- The UI is plain HTML, CSS and JavaScript, served by a small Flask app.
- Arabic text uses browser bidirectional rendering (`dir="auto"`) and `unicode-bidi: plaintext`.
- The sidebar's Chat History button is a visual placeholder; persistent multi-chat history is not implemented in this starter.
- The paperclip is decorative; file uploads are not implemented.
- For deployment beyond local development, set a strong `FLASK_SECRET_KEY`, disable debug mode, and use a production WSGI server.
