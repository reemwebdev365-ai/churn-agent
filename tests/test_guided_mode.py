"""src/agent_graph.py - LangGraph agent + run_agent(user_message, session) (owner: Nada).

Plan section 7 / college requirements (Agent Loop):

    START -> node_llm --(action == "tool_call")--> node_tool --> node_llm ...
                 |
                 +--(action == "ask_user" | "final_answer")--> END

- State        : messages, iteration, tool results (+ a few bookkeeping fields).
- node_llm     : ONE LLM call = ONE iteration. It decides the action:
                   tool_call | ask_user | final_answer
                 Iteration 5 is forced to be a final answer WITHOUT tools.
- node_tool    : executes the requested tool(s), never crashes, returns the
                 result to the LLM as structured JSON (ToolMessage).
- Conditional edge: continue to node_tool, or finish.
- run_agent()  : runs the graph for ONE user message, keeps the conversation in
                 `session`, resets the iteration counter on every new message.
"""
import importlib
import json
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (AIMessage, AnyMessage, HumanMessage,
                                     SystemMessage, ToolMessage)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from shared.rules import ALLOWED, REQUIRED
from src.agent_tools import ALL_TOOLS
from src.prompts import FINAL_ANSWER_INSTRUCTION, SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

log = logging.getLogger("churn_agent")

MAX_ITERATIONS = 5          # college requirement: at most 5 iterations
MAX_MALFORMED_RETRIES = 1   # a malformed LLM tool call is retried ONCE per user message
DEFAULT_MODEL = "openai/gpt-oss-120b"      # Groq (this model is available on our keys)
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"         # local model for the offline demo
DEFAULT_OLLAMA_NUM_CTX = 8192              # tokens (Ollama default is only 4096)
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"  # 127.0.0.1 is faster than localhost on Windows

ACTION_TOOL_CALL = "tool_call"
ACTION_ASK_USER = "ask_user"
ACTION_FINAL = "final_answer"

_TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


# ==========================================================================
# 0) Logging: use src/logger.py (Mostafa) when it exists, otherwise a SAFE
#    temporary fallback with the same signature. Resolved at call time, so when
#    Mostafa's logger is merged nothing in this file has to change.
# ==========================================================================
_RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


def _fallback_log_iteration(iteration, action, tool_name, tool_input, tool_output,
                            reasoning=None):
    """TEMPORARY fallback (same signature as Mostafa's log_iteration): prints one
    line to the console and appends one JSON line to logs/<run_time>.jsonl."""
    record = {"time": datetime.now().isoformat(timespec="seconds"),
              "iteration": iteration, "action": action, "tool_name": tool_name,
              "tool_input": tool_input, "tool_output": tool_output,
              "reasoning": reasoning}
    line = json.dumps(record, ensure_ascii=False, default=str)
    print(f"[iter {iteration}] {action}" + (f" -> {tool_name}" if tool_name else ""))
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"{_RUN_ID}.jsonl", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _get_log_fn():
    try:
        fn = getattr(importlib.import_module("src.logger"), "log_iteration", None)
        if callable(fn):
            return fn
    except Exception:  # logger missing / broken -> fallback
        pass
    return _fallback_log_iteration


def _log(iteration, action, tool_name=None, tool_input=None, tool_output=None,
         reasoning=None):
    """Logging must NEVER break the agent."""
    try:
        _get_log_fn()(iteration, action, tool_name, tool_input, tool_output,
                      reasoning=reasoning)
    except Exception:
        log.exception("log_iteration failed (ignored)")


# ==========================================================================
# 1) State
# ==========================================================================
class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # whole conversation (kept per session)
    iteration: int                    # LLM calls used for the CURRENT user message (0..5)
    action: str                       # last decision of node_llm (drives the conditional edge)
    tool_results: list[dict]          # [{iteration, tool, input, output}] for the current message
    failed_calls: dict[str, str]      # call signature -> error_code (never repeat these)
    malformed_retries: int            # malformed-tool-call retries used for the current message
    customer_features: Optional[dict]  # features of the last successful predict_churn (what-if)


# ==========================================================================
# 2) Small helpers
# ==========================================================================
def _text(content: Any) -> str:
    """AIMessage.content can be a str or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else p.get("text", "")
                       for p in content if isinstance(p, (str, dict)))
    return "" if content is None else str(content)


def _is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _last_user_text(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return _text(m.content)
    return ""


def _err(code, message, **extra):
    return {"status": "error", "error_code": code, "message": message, **extra}


def _signature(name, args) -> str:
    return f"{name}|{json.dumps(args, sort_keys=True, default=str)}"


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _ok_results(state) -> list:
    return [r for r in state.get("tool_results", []) if r["output"].get("status") == "ok"]


def _is_ollama() -> bool:
    return os.getenv("LLM_PROVIDER", "groq").strip().lower() == "ollama"


# ==========================================================================
# 3) LLM factory (Groq / Ollama). Tests inject a fake LLM instead.
# ==========================================================================
_LLM_CACHE = {}


def get_llm():
    """Chat model, temperature=0. LLM_PROVIDER in .env chooses it (plan section 8):
      groq   (default) -> ChatGroq,   model = LLM_MODEL
      ollama           -> ChatOllama, model = OLLAMA_MODEL (offline demo, no internet)"""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

    if provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
        base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).strip()
        try:
            num_ctx = int(os.getenv("OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX))
        except ValueError:
            num_ctx = DEFAULT_OLLAMA_NUM_CTX
        key = ("ollama", model, base_url, num_ctx)
        if key not in _LLM_CACHE:
            from langchain_ollama import ChatOllama
            _LLM_CACHE[key] = ChatOllama(model=model, temperature=0, base_url=base_url,
                                         num_ctx=num_ctx)
        return _LLM_CACHE[key]

    if provider != "groq":
        raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}'. Use 'groq' or 'ollama'.")

    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_key_here":
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and put "
                           "your Groq API key in it.")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    if (model, key) not in _LLM_CACHE:
        from langchain_groq import ChatGroq
        _LLM_CACHE[(model, key)] = ChatGroq(model=model, temperature=0, api_key=key)
    return _LLM_CACHE[(model, key)]


# ==========================================================================
# 4) Missing-field guard (plan: ask for ALL missing fields in ONE question,
#    and never call predict_churn before the required fields are complete)
# ==========================================================================
_FIELD_HINTS = {"tenure": "tenure (months, whole number from 0 to 72)",
                "MonthlyCharges": "MonthlyCharges (number greater than 0)"}


def _field_hint(field: str) -> str:
    if field in _FIELD_HINTS:
        return _FIELD_HINTS[field]
    return f"{field} ({' / '.join(ALLOWED[field])})"


def _missing_required(features) -> list:
    if not isinstance(features, dict):
        return []
    return [k for k in REQUIRED if features.get(k) in (None, "")]


_FEATURE_NAMES = set(ALLOWED) | set(REQUIRED) | {"tenure", "MonthlyCharges", "TotalCharges"}


def _normalize_predict_args(args) -> dict:
    """Repair common local-model argument shapes (flat keys or JSON string) before validation."""
    if not isinstance(args, dict):
        return args
    feats = args.get("features")
    if isinstance(feats, str):
        try:
            parsed = json.loads(feats)
            if isinstance(parsed, dict):
                return {**args, "features": parsed}
        except ValueError:
            pass
    if feats is None or feats == {}:
        flat = {k: v for k, v in args.items() if k in _FEATURE_NAMES}
        if flat:
            rest = {k: v for k, v in args.items() if k not in _FEATURE_NAMES and k != "features"}
            return {**rest, "features": flat}
    return args


def _ask_question(missing: list, arabic: bool) -> str:
    lines = "\n".join(f"- {_field_hint(f)}" for f in missing)
    if arabic:
        return ("عشان أقدر أتوقع احتمال الـ churn لازم أعرف البيانات دي عن العميل:\n"
                f"{lines}\nابعتهم كلهم في رسالة واحدة (القيم تتكتب بالإنجليزي زي ما هي فوق).")
    return ("To predict churn I still need these customer details:\n"
            f"{lines}\nPlease send all of them in one message.")


def _customer_context(features: Optional[dict]) -> str:
    if not features:
        return ""
    return ("\n\nKNOWN CUSTOMER FEATURES (from the last successful predict_churn in this "
            "conversation, JSON):\n" + _dump(features) +
            "\nFor a follow-up or what-if question about the same customer, copy ALL of "
            "these features and change ONLY the value the user asked to change. If the "
            "user is clearly talking about a different customer, ignore them.")


# ==========================================================================
# 5) Calling the LLM safely (malformed tool calls, provider errors)
# ==========================================================================
_MALFORMED_MARKERS = ("tool_use_failed", "failed to call a function",
                      "tool call validation failed", "failed_generation")


def _coerce_ai(ai: Any):
    """Validate + normalise an LLM response.
    Returns (AIMessage, None) or (None, reason) when the tool call is malformed."""
    if getattr(ai, "invalid_tool_calls", None):
        return None, "invalid_tool_calls: " + _dump(ai.invalid_tool_calls)[:200]
    calls = []
    for i, tc in enumerate(getattr(ai, "tool_calls", None) or []):
        name, args = tc.get("name"), tc.get("args")
        if name not in _TOOLS_BY_NAME:
            return None, f"unknown tool name: {name!r}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None, f"arguments of {name} are not valid JSON"
        if not isinstance(args, dict):
            return None, f"arguments of {name} must be an object"
        if isinstance(args.get("features"), str):
            try:
                args = {**args, "features": json.loads(args["features"])}
            except ValueError:
                pass
        calls.append({"name": name, "args": args, "type": "tool_call",
                      "id": tc.get("id") or f"call_{i}_{uuid.uuid4().hex[:8]}"})
    text = _text(getattr(ai, "content", ""))
    if not calls and not text.strip():
        return None, "empty response (no text and no tool call)"
    return AIMessage(content=text, tool_calls=calls), None


def _call_llm(runnable, messages):
    """-> (AIMessage, None) | (None, ("malformed" | "llm_error", detail)). Never raises."""
    try:
        raw = runnable.invoke(messages)
    except Exception as e:
        detail = f"{type(e).__name__}: {str(e)[:200]}"
        if any(m in str(e).lower() for m in _MALFORMED_MARKERS):
            return None, ("malformed", detail)
        return None, ("llm_error", detail)
    ai, reason = _coerce_ai(raw)
    if reason:
        return None, ("malformed", reason)
    return ai, None


_LOCAL_MODEL_HINT = """

LOCAL MODEL GROUNDING & WORKFLOW RULES:
- Out-of-scope questions (geography, math, coding, general trivia unrelated to telecom churn/retention): DO NOT answer the question at all (never give the fact first). Reply ONLY with a polite refusal stating you only handle customer churn prediction, retention offers, and retention policies.
- General policy, offer rules, or customer communication questions (when NO specific customer is mentioned): call search_retention_docs immediately; do NOT ask for customer details.
- Arabic customer messages: extract the English schema values directly and call predict_churn immediately without asking again:
  * "مدته X شهور" / "مدة X" -> tenure: X (integer)
  * "عقده شهري" / "شهري" -> Contract: "Month-to-month"; "سنة" -> "One year"; "سنتين" -> "Two year"
  * "فاتورته Y" / "بيدفع Y" -> MonthlyCharges: Y (number)
  * "الإنترنت Fiber optic" / "فايبر" -> InternetService: "Fiber optic"; "DSL" -> "DSL"; "بدون نت" -> "No"
  * "بيدفع Electronic check" -> PaymentMethod: "Electronic check" (or "Mailed check" / "Bank transfer (automatic)" / "Credit card (automatic)")
- Complete customer workflow: after predict_churn succeeds, dynamically call query_graph (e.g., offers_for_plan with the customer's plan) AND search_retention_docs (for offer details and customer communication guidelines) BEFORE writing the final answer.
- Offer count by risk_level: Low -> 0 offers (say no discount is needed); Medium -> recommend at most 1 offer; High -> recommend at most 2 offers (mention any other eligible offer only by name as "also eligible").
- Language rule: If the user writes in Arabic, write the ENTIRE final answer in Arabic (keep English offer names in parentheses if helpful, e.g. خصم الولاء لمدة 12 شهرًا (12-Month Loyalty Discount)).
- Final answer quality: include churn probability, risk level, top factors, segments, plan, assumed_defaults, and a brief note that the prediction is an estimate (not a final decision). Do NOT invent sample customer scripts or text inside quotation marks ("..."). For what-if questions, explicitly compare BEFORE vs AFTER probability and risk level."""


def _system_message(state) -> SystemMessage:
    extra = _LOCAL_MODEL_HINT if _is_ollama() else ""
    return SystemMessage(content=SYSTEM_PROMPT + extra + _customer_context(state.get("customer_features")))


# ==========================================================================
# 6) Tool execution (never raises) + deterministic fallback answer
# ==========================================================================
def _execute_tool(name: str, args: dict) -> dict:
    tool = _TOOLS_BY_NAME.get(name)
    if tool is None:
        return _err("INVALID_INPUT", f"unknown tool '{name}'", names_valid=list(_TOOLS_BY_NAME))
    try:
        out = tool.invoke(args)
    except ValidationError as e:
        first = e.errors()[0] if e.errors() else {}
        extra = {}
        if name == "query_graph":
            enum = tool.args.get("query_type", {}).get("enum")
            if enum:
                extra["names_valid"] = enum
        where = ".".join(str(p) for p in first.get("loc", ()))
        return _err("INVALID_INPUT", f"invalid arguments for {name}: {where}: {first.get('msg', '')}",
                    **extra)
    except Exception as e:
        return _err("TOOL_ERROR", f"{name} raised {type(e).__name__}: {e}")
    if not isinstance(out, dict) or out.get("status") not in ("ok", "error"):
        return _err("TOOL_ERROR", f"{name} returned an unexpected output")
    return out


def _describe(tr: dict) -> tuple:
    """(is_ok, one-line description) built ONLY from the tool output."""
    out, tool = tr["output"], tr["tool"]
    if out.get("status") != "ok":
        return False, f"{tool}: {out.get('error_code')} - {out.get('message')}"
    if tool == "predict_churn":
        s = (f"predict_churn: prediction={out.get('prediction')}, "
             f"churn_probability={out.get('churn_probability')}, risk_level={out.get('risk_level')}, "
             f"plan={out.get('plan')}, segments={out.get('segments')}, "
             f"eligible_offers={out.get('eligible_offers')}")
        if out.get("assumed_defaults"):
            s += f", assumed_defaults={out['assumed_defaults']}"
        return True, s
    if tool == "search_retention_docs":
        return True, ("search_retention_docs: sources=" +
                      str([r.get("source") for r in out.get("results", [])]))
    return True, f"{tool}({tr['input']}): {_dump(out.get('results'))[:300]}"


def _fallback_answer(tool_results: list, arabic: bool, reason: str) -> str:
    """Deterministic summary used when the LLM cannot produce an answer.
    Contains ONLY facts taken from tool outputs."""
    found, missing = [], []
    for tr in tool_results:
        ok, line = _describe(tr)
        (found if ok else missing).append(line)
    if arabic:
        head = "معرفتش أكمّل التحليل بشكل كامل. ده ملخص اللي جه من الأدوات بس:"
        a, b = "اللي لقيته:", "اللي لسه ناقص أو فشل:"
        none, note = "مفيش", "التوقع تقديري ومش قرار نهائي."
        why = f"السبب: {reason}"
    else:
        head = "I could not complete the analysis. Here is only what the tools returned:"
        a, b = "Found:", "Still missing / failed:"
        none, note = "nothing", "The prediction is an estimate, not a final decision."
        why = f"Reason: {reason}"
    f_txt = "\n".join(f"- {x}" for x in found) or f"- {none}"
    m_txt = "\n".join(f"- {x}" for x in missing) or f"- {none}"
    return f"{head}\n\n{a}\n{f_txt}\n\n{b}\n{m_txt}\n\n{why}\n{note}"


def _plain_history(messages) -> list:
    """Conversation WITHOUT tool-call plumbing (used for the forced final answer):
    only user texts and assistant texts."""
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append(m)
        elif isinstance(m, AIMessage) and not m.tool_calls and _text(m.content).strip():
            out.append(m)
    return out


# ==========================================================================
# 6b) Dynamic reflection helper for local Ollama models:
#     Instead of hardcoding tool calls in Python, if the local LLM tries to
#     finish early right after predict_churn without checking query_graph or
#     search_retention_docs, we prompt the LLM once to call the missing tool(s)
#     itself so tool selection remains 100% LLM-driven.
# ==========================================================================
def _last_ok_predict_idx(results: list) -> Optional[int]:
    idx = [i for i, r in enumerate(results)
           if r["tool"] == "predict_churn" and r["output"].get("status") == "ok"]
    return idx[-1] if idx else None


def _missing_followup_hint(results: list) -> Optional[str]:
    """Return a reflection hint if predict_churn succeeded in this turn but the
    local LLM has not yet attempted query_graph or search_retention_docs."""
    i = _last_ok_predict_idx(results)
    if i is None:
        return None
    out = results[i]["output"]
    attempted_after = {r["tool"] for r in results[i + 1:]}
    missing_steps = []
    plan = out.get("plan")
    if "query_graph" not in attempted_after and plan:
        missing_steps.append(
            f'call `query_graph(query_type="offers_for_plan", name="{plan}")` to verify offer eligibility conditions'
        )
    if "search_retention_docs" not in attempted_after:
        offers = ", ".join(str(o) for o in (out.get("eligible_offers") or [])) or "retention offers"
        missing_steps.append(
            f'call `search_retention_docs` to retrieve details for ({offers}) and customer communication guidelines'
        )
    if not missing_steps:
        return None
    return (
        "[SYSTEM REMINDER] Do not write the final answer yet. You must gather grounded policy and graph "
        "details first: " + " AND ".join(missing_steps) + ". Call the needed tool(s) now."
    )


def _clean_local_text(text: str) -> str:
    """Remove invented quoted scripts from local model answers while preserving facts."""
    cleaned = re.sub(r'\s*:\s*"[^"\n]{15,}"', "", text)
    cleaned = re.sub(r'"[^"\n]{20,}"', "", cleaned)
    return cleaned.strip()


# ==========================================================================
# 7) The graph
# ==========================================================================
def build_graph(llm):
    """Compile the LangGraph workflow around a chat model (real ChatGroq/Ollama or a fake)."""
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def _finish(state, iteration, text, action, reasoning=None, extra=None):
        _log(iteration, action, None, None, {"answer": text}, reasoning)
        update = {"messages": [AIMessage(content=text)], "iteration": iteration,
                  "action": action}
        update.update(extra or {})
        return update

    # ---------------------------------------------------------------- node_llm
    def node_llm(state: AgentState) -> dict:
        iteration = state.get("iteration", 0) + 1      # the counter lives in the State
        messages = state["messages"]
        arabic = _is_arabic(_last_user_text(messages))
        results = state.get("tool_results", [])

        # ---- iteration 5: NO tools, forced final answer (found + still missing)
        if iteration >= MAX_ITERATIONS:
            payload = _dump([{"tool": r["tool"], "input": r["input"], "output": r["output"]}
                             for r in results]) if results else "(no tool was called)"
            forced = _plain_history(messages) + [HumanMessage(
                content=f"{FINAL_ANSWER_INSTRUCTION}\n\nTool results collected for the "
                        f"current request (JSON):\n{payload}")]
            ai, problem = _call_llm(llm, [_system_message(state)] + forced)
            text = _text(ai.content).strip() if ai else ""
            if not text:
                reason = problem[1] if problem else "empty final answer"
                text = _fallback_answer(results, arabic, f"max iterations reached ({reason})")
            return _finish(state, iteration, text, ACTION_FINAL,
                           reasoning=f"iteration {MAX_ITERATIONS}: forced final answer, no tools")

        # ---- iterations 1..4: the LLM dynamically decides tools or answers
        retries = state.get("malformed_retries", 0)
        hint = None
        while True:
            prompt = [_system_message(state)] + list(messages)
            if hint:
                prompt.append(HumanMessage(content=hint))
            ai, problem = _call_llm(llm_with_tools, prompt)
            if problem is None:
                break
            kind, detail = problem
            log.warning("iteration %s: %s (%s)", iteration, kind, detail)
            if kind == "malformed" and retries < MAX_MALFORMED_RETRIES:
                retries += 1
                hint = ("[SYSTEM NOTICE] Your previous tool call was malformed "
                        f"({detail[:150]}). Call a tool again using the exact tool name and "
                        "valid JSON arguments from its schema, or answer in plain text.")
                continue
            text = _fallback_answer(results, arabic, f"{kind}: {detail}")
            return _finish(state, iteration, text, ACTION_FINAL,
                           reasoning=f"{kind}; gave a safe final answer",
                           extra={"malformed_retries": retries})

        # For local Ollama models: if the LLM tried to stop right after predict_churn
        # without querying the graph or retention docs yet, nudge it once so the LLM
        # itself dynamically generates those tool calls.
        if _is_ollama() and not ai.tool_calls and iteration < MAX_ITERATIONS - 1:
            followup_hint = _missing_followup_hint(results)
            if followup_hint:
                ai2, problem2 = _call_llm(
                    llm_with_tools,
                    [_system_message(state)] + list(messages) + [HumanMessage(content=followup_hint)],
                )
                if problem2 is None and ai2 is not None:
                    ai = ai2

        extra = {"malformed_retries": retries}

        if ai.tool_calls:
            # Required fields must be complete BEFORE predict_churn is called.
            for tc in ai.tool_calls:
                if tc["name"] == "predict_churn":
                    tc["args"] = _normalize_predict_args(tc["args"])
                    missing = _missing_required(tc["args"].get("features", {}))
                    if missing:
                        return _finish(state, iteration, _ask_question(missing, arabic),
                                       ACTION_ASK_USER,
                                       reasoning=f"missing required fields: {missing}",
                                       extra=extra)
            return {"messages": [ai], "iteration": iteration, "action": ACTION_TOOL_CALL, **extra}

        text = _text(ai.content).strip()
        if _is_ollama():
            if not _ok_results(state):
                low = text.lower().lstrip()
                if ("not related to customer churn" in low or "out of scope" in low) and not low.startswith(("i'm sorry", "sorry", "i cannot", "i can only", "عذراً", "آسف")):
                    text = ("عذراً، هذا السؤال خارج نطاق عملي. أستطيع المساعدة فقط في توقع مغادرة العملاء وعروض وسياسات الاحتفاظ بهم."
                            if arabic else
                            "I'm sorry, that question is out of scope. I can only help with customer churn prediction, retention offers, and retention policies.")
            else:
                text = _clean_local_text(text)

        asks = text.endswith(("?", "؟")) and not _ok_results(state)
        return _finish(state, iteration, text, ACTION_ASK_USER if asks else ACTION_FINAL,
                       reasoning="LLM answered without calling a tool", extra=extra)

    # --------------------------------------------------------------- node_tool
    def node_tool(state: AgentState) -> dict:
        iteration = state.get("iteration", 0)
        last = state["messages"][-1]
        results = list(state.get("tool_results", []))
        failed = dict(state.get("failed_calls", {}))
        features = state.get("customer_features")
        reasoning = _text(last.content).strip() or None
        tool_messages = []

        for tc in last.tool_calls:
            name, args = tc["name"], tc["args"]
            sig = _signature(name, args)
            if sig in failed:  # never repeat the same call with the same failing input
                output = _err(failed[sig],
                              "Repeated call blocked: this exact call already failed in this "
                              "request. Change the input or explain to the user what is missing.",
                              repeat_blocked=True)
            else:
                output = _execute_tool(name, args)
                if output.get("status") != "ok":
                    failed[sig] = output.get("error_code", "TOOL_ERROR")
                elif name == "predict_churn" and isinstance(args.get("features"), dict):
                    features = dict(args["features"])  # remembered for what-if questions
            _log(iteration, ACTION_TOOL_CALL, name, args, output, reasoning)
            results.append({"iteration": iteration, "tool": name, "input": args, "output": output})
            tool_messages.append(ToolMessage(content=_dump(output), tool_call_id=tc["id"], name=name))

        return {"messages": tool_messages, "tool_results": results, "failed_calls": failed,
                "customer_features": features}

    # ---------------------------------------------------------- conditional edge
    def route_after_llm(state: AgentState) -> str:
        return "node_tool" if state.get("action") == ACTION_TOOL_CALL else END

    g = StateGraph(AgentState)
    g.add_node("node_llm", node_llm)
    g.add_node("node_tool", node_tool)
    g.add_edge(START, "node_llm")
    g.add_conditional_edges("node_llm", route_after_llm, {"node_tool": "node_tool", END: END})
    g.add_edge("node_tool", "node_llm")
    return g.compile()


# ==========================================================================
# 8) Public API
# ==========================================================================
def new_session() -> dict:
    """A session = the conversation (kept for the whole chat) + remembered customer."""
    return {"messages": [], "customer_features": None, "last_run": None}


def run_agent(user_message, session, llm=None) -> str:
    """Run the agent for ONE user message and return the reply text.

- `session` is a dict (see new_session()); it is updated in place, so the
      conversation (and the last customer's features) persist across calls.
- The iteration counter is reset to 0 for every new user message.
- `llm` is optional: tests pass a fake chat model; otherwise ChatGroq/ChatOllama is used.
- Never raises: every failure becomes a polite message.
    """
    if not isinstance(session, dict):
        session = new_session()
    session.setdefault("messages", [])
    session.setdefault("customer_features", None)

    if not isinstance(user_message, str) or not user_message.strip():
        return "Please type your question. / اكتب سؤالك من فضلك."
    user_message = user_message.strip()
    history = list(session["messages"])
    human = HumanMessage(content=user_message)

    def _abort(reply: str) -> str:
        session["messages"] = history + [human, AIMessage(content=reply)]
        session["last_run"] = {"iterations": 0, "action": ACTION_FINAL, "tool_results": []}
        return reply

    try:
        graph = build_graph(llm or get_llm())
    except Exception as e:
        msg = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}"
        return _abort(f"I could not start the language model: {msg}")

    state_in = {"messages": history + [human],
                "iteration": 0,                    # reset for every new user message
                "action": "", "tool_results": [], "failed_calls": {},
                "malformed_retries": 0,
                "customer_features": session.get("customer_features")}
    try:
        out = graph.invoke(state_in, config={"recursion_limit": 30})
    except Exception as e:  # last safety net: the CLI must never crash
        log.exception("graph failed")
        return _abort(f"Something went wrong while processing your request "
                      f"({type(e).__name__}). Please try again.")

    session["messages"] = list(out["messages"])
    session["customer_features"] = out.get("customer_features")
    session["last_run"] = {"iterations": out.get("iteration", 0), "action": out.get("action"),
                           "tool_results": out.get("tool_results", [])}
    for m in reversed(out["messages"]):
        if isinstance(m, AIMessage) and not m.tool_calls:
            return _text(m.content)
    return "I could not produce an answer."