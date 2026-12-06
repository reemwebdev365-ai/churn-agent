"""CLI - owner: Mostafa. See project.docx (section 10)."""
"""src/main.py - Interactive CLI entry point for the Churn Retention Agent."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.agent_graph import (DEFAULT_MODEL, DEFAULT_OLLAMA_MODEL, new_session,
                             run_agent)


def _banner() -> None:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    model = (
        os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        if provider == "ollama"
        else os.getenv("LLM_MODEL", DEFAULT_MODEL)
    )
    mock = os.getenv("USE_MOCK", "false").strip().lower() == "true"

    print("=" * 72)
    print("  Telecom Customer Churn & Retention Agent")
    print(f"  Mode: {provider.upper()} ({model}) | Tools: {'MOCK' if mock else 'LIVE'}")
    print("-" * 72)
    print("  Commands: 'new' = reset customer session | 'exit' = quit")
    print("=" * 72)


def main() -> None:
    _banner()
    session = new_session()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Exiting. Goodbye!")
            break
        if user_input.lower() in ("new", "reset", "clear"):
            session = new_session()
            print("[Session reset — ready for a new customer]")
            continue

        print()
        reply = run_agent(user_input, session)
        print(f"\nAgent:\n{reply}")
        print("-" * 72)


if __name__ == "__main__":
    main()