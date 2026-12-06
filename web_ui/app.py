"""Flask web UI for the existing Customer Churn Retention Agent."""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from threading import Lock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from flask import Flask, jsonify, render_template, request, session
from src.agent_graph import new_session, run_agent

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-local-dev-secret")

_AGENT_SESSIONS: dict[str, dict] = {}
_LOCK = Lock()


def get_agent_session(client_chat_id: str | None = None) -> tuple[str, dict]:
    chat_id = (client_chat_id or session.get("chat_id") or "").strip()
    with _LOCK:
        if not chat_id:
            chat_id = uuid.uuid4().hex
        if chat_id not in _AGENT_SESSIONS:
            _AGENT_SESSIONS[chat_id] = new_session()
        session["chat_id"] = chat_id
        return chat_id, _AGENT_SESSIONS[chat_id]


def collect_sources(agent_session: dict) -> list[str]:
    """Collect source labels only when the agent's tools returned them."""
    found: list[str] = []
    last_run = agent_session.get("last_run") or {}
    for result in last_run.get("tool_results", []):
        output = result.get("output") or {}
        if result.get("tool") == "search_retention_docs" and output.get("status") == "ok":
            for item in output.get("results", []):
                source = item.get("source")
                if source and source not in found:
                    found.append(str(source))
    return found


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"error": "اكتبي رسالة الأول."}), 400

    chat_id, agent_session = get_agent_session(data.get("chat_id"))
    answer = run_agent(message, agent_session)
    return jsonify({
        "chat_id": chat_id,
        "answer": answer,
        "sources": collect_sources(agent_session),
    })


@app.post("/api/new-chat")
def new_chat():
    data = request.get_json(silent=True) or {}
    old_id = (data.get("chat_id") or session.get("chat_id") or "").strip()
    with _LOCK:
        if old_id:
            _AGENT_SESSIONS.pop(old_id, None)
        new_id = uuid.uuid4().hex
        _AGENT_SESSIONS[new_id] = new_session()
    session["chat_id"] = new_id
    return jsonify({"ok": True, "chat_id": new_id})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)