"""log_iteration(iteration, action, tool_name, tool_input, tool_output, reasoning=None) - owner: Mostafa. See project.docx (section 7)."""

"""src/logger.py - Structured iteration logger for the Churn Retention Agent."""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
_SESSION_LOG_FILE = LOG_DIR / f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"


def log_iteration(
    iteration: int,
    action: str,
    tool_name: Optional[str] = None,
    tool_input: Optional[Any] = None,
    tool_output: Optional[Any] = None,
    reasoning: Optional[str] = None,
) -> None:
    """Log one agent loop iteration to console and a JSONL audit file."""
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "iteration": iteration,
        "action": action,
        "tool_name": tool_name,
        "tool_input": tool_input,
        "tool_output": tool_output,
        "reasoning": reasoning,
    }

    if os.getenv("AGENT_QUIET_LOG", "0") != "1":
        target = f" -> {tool_name}" if tool_name else ""
        status = ""
        if isinstance(tool_output, dict) and "status" in tool_output:
            status = f" [{tool_output['status']}]"
        print(f"  [iter {iteration}] {action}{target}{status}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(_SESSION_LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")