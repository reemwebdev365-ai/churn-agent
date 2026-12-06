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
import time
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
# 3) LLM factory (Groq). Tests inject a fake LLM instead.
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
        # Ollama silently truncates prompts longer than its default context window
        # (4096 tokens); our system prompt + tool schemas + tool results get close to it.
        try:
            num_ctx = int(os.getenv("OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX))
        except ValueError:
            num_ctx = DEFAULT_OLLAMA_NUM_CTX
        key = ("ollama", model, base_url, num_ctx)
        if key not in _LLM_CACHE:
            from langchain_ollama import ChatOllama
            _LLM_CACHE[key] = ChatOllama(model=model, temperature=0, base_url=base_url,
                                         num_ctx=num_ctx,
                                         keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"))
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
    return f"{field} ({' / '.join(ALLOWED[field])})"  # allowed values come from shared/rules.py


def _missing_required(features) -> list:
    if not isinstance(features, dict):
        return []  # not a dict -> let the tool layer report INVALID_INPUT
    return [k for k in REQUIRED if features.get(k) in (None, "")]


# Small local models (e.g. qwen2.5 on Ollama) often get the SHAPE of the arguments wrong:
#   {"tenure": 5, "Contract": ...}              (flat, without the "features" wrapper)
#   {"features": "{\"tenure\": 5, ...}"}        (a JSON string instead of an object)
# Repair both shapes BEFORE the missing-field guard, so a model that did read the customer
# message is not asked for data it already has. A correct call is never changed.
_FEATURE_NAMES = set(ALLOWED) | set(REQUIRED) | {"tenure", "MonthlyCharges", "TotalCharges"}


def _normalize_predict_args(args) -> dict:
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


# ---- guard: the model must not silently CHANGE a value the user wrote (e.g. a "Weekly"
# contract sent to predict_churn as "Month-to-month"). Every categorical value sent to
# predict_churn must be supported by what the user actually wrote (English messages only).
def _extract_partial(text: str) -> dict:
    """Regex reading of the categorical fields (English synonyms + a few Arabic ones)."""
    t = (text or "").lower()
    f = {}
    if re.search(r"month[\s-]*to[\s-]*month|monthly\s+(?:contract|plan|basis)|شهري|شهر بشهر", t):
        f["Contract"] = "Month-to-month"
    elif re.search(r"two[\s-]*years?|2[\s-]*years?|سنتين", t):
        f["Contract"] = "Two year"
    elif re.search(r"one[\s-]*years?|1[\s-]*years?|annual|yearly|سنة واحدة|عقد سنة|سنوي", t):
        f["Contract"] = "One year"
    if re.search(r"fib(?:er|re)|فايبر|فيبر", t):
        f["InternetService"] = "Fiber optic"
    elif re.search(r"\bdsl\b|دي ?اس ?ال", t):
        f["InternetService"] = "DSL"
    elif re.search(r"no internet|without internet|بدون إنترنت|من غير انترنت", t):
        f["InternetService"] = "No"
    if re.search(r"electronic[\s-]*check|e-?check|إلكتروني|الكتروني", t):
        f["PaymentMethod"] = "Electronic check"
    elif re.search(r"mailed[\s-]*check", t):
        f["PaymentMethod"] = "Mailed check"
    elif re.search(r"bank[\s-]*transfer", t):
        f["PaymentMethod"] = "Bank transfer (automatic)"
    elif re.search(r"credit[\s-]*card|كريديت|بطاقة ائتمان", t):
        f["PaymentMethod"] = "Credit card (automatic)"
    return f


def _norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def _unsupported_values(features, state) -> list:
    """Fields whose value was not written by the user (nor already known for this customer)."""
    if not isinstance(features, dict):
        return []
    said = " ".join(_text(m.content) for m in state["messages"] if isinstance(m, HumanMessage))
    if _is_arabic(said):
        return []                       # Arabic wording is too free to check safely
    seen = _extract_partial(said)
    known = state.get("customer_features") or {}
    # only when the user DID talk about the field (so a message that never mentions it,
    # e.g. a what-if that reuses old values, is left alone)
    topic = {"Contract": r"contract", "InternetService": r"internet|fib(?:er|re)|\bdsl\b",
             "PaymentMethod": r"payment|pays?\b|paying|check|cheque|card|transfer"}
    low = said.lower()
    bad = []
    for field in ("Contract", "InternetService", "PaymentMethod"):
        v = features.get(field)
        if v is None or v == "" or known.get(field) == v:
            continue
        if not re.search(topic[field], low):
            continue
        if _norm(v) in _norm(said) or seen.get(field) == v:
            continue
        bad.append(field)
    return bad


def _ask_unsupported(bad: list, arabic: bool) -> str:
    lines = "\n".join(f"- {f}: {' / '.join(ALLOWED[f])}" for f in bad)
    if arabic:
        return ("القيم دي في رسالتك مش واضحة أو مش من القيم المسموحة، فمشغّلتش التوقع:\n"
                f"{lines}\nابعتها تاني بإحدى القيم المسموحة.")
    return ("I could not match these values in your message with the allowed ones, so I did "
            f"not run the prediction:\n{lines}\nPlease resend them using one of the allowed values.")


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
        if isinstance(args, str):  # some models send JSON as a string
            try:
                args = json.loads(args)
            except ValueError:
                return None, f"arguments of {name} are not valid JSON"
        if not isinstance(args, dict):
            return None, f"arguments of {name} must be an object"
        if isinstance(args.get("features"), str):  # features sent as a JSON string
            try:
                args = {**args, "features": json.loads(args["features"])}
            except ValueError:
                pass  # leave it: the tool layer will answer INVALID_INPUT
        calls.append({"name": name, "args": args, "type": "tool_call",
                      "id": tc.get("id") or f"call_{i}_{uuid.uuid4().hex[:8]}"})
    text = _text(getattr(ai, "content", ""))
    if not calls and not text.strip():
        return None, "empty response (no text and no tool call)"
    return AIMessage(content=text, tool_calls=calls), None


# The local Ollama runner sometimes dies on the first request after the model is loaded
# ("llama-server process has terminated"). Ollama restarts it, so ONE retry is enough.
_RUNNER_DIED_MARKERS = ("process has terminated", "unexpectedly stopped", "runner process")


def _call_llm(runnable, messages):
    """-> (AIMessage, None) | (None, ("malformed" | "llm_error", detail)). Never raises."""
    raw = None
    for attempt in (1, 2):
        try:
            raw = runnable.invoke(messages)
            break
        except Exception as e:  # provider error, rate limit, bad generation ...
            detail = f"{type(e).__name__}: {str(e)[:200]}"
            if any(m in str(e).lower() for m in _MALFORMED_MARKERS):
                return None, ("malformed", detail)
            if attempt == 1 and any(m in str(e).lower() for m in _RUNNER_DIED_MARKERS):
                log.warning("local model runner died, retrying once: %s", detail)
                time.sleep(3)
                continue
            return None, ("llm_error", detail)
    ai, reason = _coerce_ai(raw)
    if reason:
        return None, ("malformed", reason)
    return ai, None


_LOCAL_MODEL_HINT = """

LOCAL MODEL REMINDERS:
- Out-of-scope questions (geography, math, coding, general trivia unrelated to telecom churn/retention): DO NOT answer the question at all (never give the fact first). Reply ONLY with a polite refusal stating you only handle customer churn prediction, retention offers, and retention policies (in Arabic, reply ONLY with: "عذراً، هذا السؤال خارج نطاق عملي. أستطيع المساعدة فقط في توقع مغادرة العملاء وعروض وسياسات الاحتفاظ بهم.").
- General policy, offer rules, or customer communication questions (when NO specific customer is mentioned): call search_retention_docs immediately; do NOT ask for customer details.
- Arabic customer messages: extract the English schema values directly and call predict_churn immediately without asking again:
  * "مدته X شهور" / "مدة X" -> tenure: X (integer)
  * "عقده شهري" / "شهري" -> Contract: "Month-to-month"; "سنة" -> "One year"; "سنتين" -> "Two year"
  * "فاتورته Y" / "بيدفع Y" -> MonthlyCharges: Y (number)
  * "الإنترنت Fiber optic" / "فايبر" -> InternetService: "Fiber optic"; "DSL" -> "DSL"; "بدون نت" -> "No"
  * "بيدفع Electronic check" -> PaymentMethod: "Electronic check" (or "Mailed check" / "Bank transfer (automatic)" / "Credit card (automatic)")
  """

def _system_message(state) -> SystemMessage:
    extra = _LOCAL_MODEL_HINT if _guided_enabled() else ""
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
    except ValidationError as e:  # arguments do not match the tool schema
        first = e.errors()[0] if e.errors() else {}
        extra = {}
        if name == "query_graph":
            enum = tool.args.get("query_type", {}).get("enum")
            if enum:
                extra["names_valid"] = enum
        where = ".".join(str(p) for p in first.get("loc", ()))
        return _err("INVALID_INPUT", f"invalid arguments for {name}: {where}: {first.get('msg', '')}",
                    **extra)
    except Exception as e:  # a tool must not raise, but if it does we survive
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
# 6b) Guided (fixed-order) offline mode - ONLY when LLM_PROVIDER=ollama.
#     Small local models often skip tools or invent facts, so the CODE runs the
#     tools in a fixed order (predict_churn -> query_graph -> search_retention_docs)
#     and the local model only writes the recommendation from their results.
#     The first step (understand the message / predict_churn) still belongs to the
#     LLM, so out-of-scope questions, missing fields and policy-only questions
#     behave exactly as in normal mode. Disable with OLLAMA_GUIDED=0.
# ==========================================================================
def _guided_enabled() -> bool:
    return (os.getenv("LLM_PROVIDER", "groq").strip().lower() == "ollama"
            and os.getenv("OLLAMA_GUIDED", "1").strip().lower() not in ("0", "false", "no"))


def _last_ok_predict(results):
    idx = [i for i, r in enumerate(results)
           if r["tool"] == "predict_churn" and r["output"].get("status") == "ok"]
    return idx[-1] if idx else None


def _guided_next_calls(results):
    """None  -> guided mode does not apply (no successful predict_churn yet);
    []    -> every fixed step is done, write the final answer;
    [..]  -> the (name, args) tool calls to run next."""
    i = _last_ok_predict(results)
    if i is None:
        return None
    out = results[i]["output"]
    later = {r["tool"] for r in results[i + 1:]}
    calls = []
    plan = out.get("plan")
    if "query_graph" not in later and plan:
        calls.append(("query_graph", {"query_type": "offers_for_plan", "name": str(plan)}))
    if "search_retention_docs" not in later:
        offers = [str(o) for o in (out.get("eligible_offers") or [])]
        if offers:
            calls.append(("search_retention_docs",
                          {"query": "how these offers work and who they are for: " + ", ".join(offers),
                           "k": 6}))
        calls.append(("search_retention_docs",
                      {"query": "customer communication guidelines tone structure "
                                "and how many offers to present by risk level", "k": 6}))
    return calls


_MAX_OFFERS_BY_RISK = {"low": 0, "medium": 1, "high": 2}


# ---- deterministic first step for the guided mode (small local models are weak here)
_SCOPE_WORDS = ("churn", "customer", "client", "offer", "retention", "retain", "plan", "contract",
                "tenure", "discount", "segment", "policy", "policies", "risk", "monthly",
                "عميل", "عرض", "عروض", "عقد", "اشتراك", "باقة", "خصم", "إلغاء", "الغاء",
                "يسيب", "هيسيب", "فاتورة", "فاتورته", "احتفاظ", "سياسة", "شريحة")


def _first_message(state) -> bool:
    return not state.get("customer_features") and not any(
        isinstance(m, AIMessage) for m in state["messages"])


def _extract_customer(text: str) -> dict:
    """Fields the user wrote: tenure, MonthlyCharges + the categorical ones."""
    t = (text or "").lower()
    f = _extract_partial(t)
    m = (re.search(r"(\d+)\s*(?:months?|شهور|شهرا|أشهر|اشهر|شهر)\b", t)
         or re.search(r"tenure\D{0,12}(\d+)", t))
    if m and 0 <= int(m.group(1)) <= 72:
        f["tenure"] = int(m.group(1))
    m = (re.search(r"(?:monthly\s*charges?|فاتورت?[هة]?|bill|charges?)\D{0,15}?(\d+(?:\.\d+)?)", t)
         or re.search(r"(\d+(?:\.\d+)?)\s*(?:monthly|per month|a month|/month|في الشهر)", t))
    if m and float(m.group(1)) > 0:
        f["MonthlyCharges"] = float(m.group(1))
    return f


def _guided_first_step(state, iteration, arabic, finish):
    """Out-of-scope refusal and customer-description parsing done by CODE, not by the model.
    Returns a node_llm update, or None (the LLM handles the message)."""
    if not _first_message(state):
        return None
    text = _last_user_text(state["messages"])
    if not any(w in text.lower() for w in _SCOPE_WORDS):
        msg = ("ده خارج نطاق شغلي: أنا بساعد في خطر إلغاء العملاء وعروض الاحتفاظ بيهم وسياساتها بس."
               if arabic else
               "That is outside my scope: I only help with customer churn risk, retention "
               "offers and retention policies.")
        return finish(state, iteration, msg, ACTION_FINAL,
                      reasoning="guided mode: no churn-related word, polite refusal")
    found = _extract_customer(text)
    if len(found) < 2:                 # not a customer description (e.g. a policy question)
        return None
    missing = _missing_required(found)
    if missing:
        return finish(state, iteration, _ask_question(missing, arabic), ACTION_ASK_USER,
                      reasoning=f"guided mode: missing required fields {missing}")
    ai = AIMessage(content="[guided offline mode] all required fields found in the message",
                   tool_calls=[{"name": "predict_churn", "args": {"features": found},
                                "type": "tool_call",
                                "id": f"call_g{iteration}_p_{uuid.uuid4().hex[:6]}"}])
    return {"messages": [ai], "iteration": iteration, "action": ACTION_TOOL_CALL}


def _previous_prediction(state):
    """(features, output) of the prediction BEFORE the current one (what-if), or None."""
    pending, preds = {}, []
    for m in state["messages"]:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                if tc["name"] == "predict_churn":
                    pending[tc["id"]] = (tc["args"] or {}).get("features", {})
        elif isinstance(m, ToolMessage) and m.name == "predict_churn":
            try:
                out = json.loads(m.content)
            except ValueError:
                continue
            if out.get("status") == "ok":
                preds.append((pending.get(m.tool_call_id, {}), out))
    return preds[-2] if len(preds) >= 2 else None


def _guided_facts(results, arabic: bool, prev=None) -> str:
    """The factual part of the answer, built by CODE only from tool outputs."""
    i = _last_ok_predict(results)
    out = results[i]["output"]
    later = results[i + 1:]
    L = ({"title": "نتيجة التوقع", "prob": "احتمال الإلغاء", "risk": "مستوى الخطورة",
          "factors": "أهم العوامل", "up": "بيزوّد الخطر", "down": "بيقلّل الخطر",
          "seg": "الشرائح", "plan": "الباقة", "offers": "العروض المؤهَّل لها",
          "assumed": "قيم افترضناها", "none": "مفيش", "cond": "الشرط",
          "graph_fail": "(تعذّر جلب شروط العروض من قاعدة المعرفة)",
          "est": "التوقع تقديري ومش قرار نهائي."}
         if arabic else
         {"title": "Prediction", "prob": "Churn probability", "risk": "Risk level",
          "factors": "Top factors", "up": "increases risk", "down": "decreases risk",
          "seg": "Segments", "plan": "Plan", "offers": "Eligible offers",
          "assumed": "Assumed values", "none": "none", "cond": "condition",
          "graph_fail": "(could not retrieve offer conditions from the knowledge graph)",
          "est": "The prediction is an estimate, not a final decision."})

    conds = {}
    graph_ok = False
    for r in later:
        if r["tool"] == "query_graph" and r["output"].get("status") == "ok":
            graph_ok = True
            for row in r["output"].get("results", []):
                if isinstance(row, dict) and row.get("offer"):
                    conds[row["offer"]] = row.get("eligibility")

    prob = out.get("churn_probability")
    prob_txt = f"{prob:.0%}" if isinstance(prob, (int, float)) else str(prob)
    lines = [f"**{L['title']}:** {out.get('prediction')}",
             f"- {L['prob']}: {prob_txt}",
             f"- {L['risk']}: {out.get('risk_level')}"]
    if prev:
        pf, po = prev
        cf = results[i]["input"].get("features", {}) if isinstance(results[i]["input"], dict) else {}
        pp = po.get("churn_probability")
        lines.insert(0, ("**قبل ← بعد:** " if arabic else "**Before → After:** ")
                     + f"{pp:.0%} ({po.get('risk_level')}) → {prob_txt} ({out.get('risk_level')})")
        changed = [f"{k}: {pf.get(k)} → {cf.get(k)}" for k in cf if pf.get(k) != cf.get(k)]
        if changed:
            lines.insert(1, ("**اللي اتغيّر:** " if arabic else "**What changed:** ") + "; ".join(changed))
    factors = out.get("top_factors") or []
    if factors:
        lines.append(f"- {L['factors']}:")
        for f in factors:
            if isinstance(f, dict):
                word = L["up"] if f.get("impact") == "increases" else L["down"]
                lines.append(f"  - {f.get('feature')} ({word})")
    segs = out.get("segments") or []
    lines.append(f"- {L['seg']}: {', '.join(map(str, segs)) if segs else L['none']}")
    lines.append(f"- {L['plan']}: {out.get('plan')}")
    offers = out.get("eligible_offers") or []
    lines.append(f"- {L['offers']}:" + ("" if offers else f" {L['none']}"))
    for o in offers:
        c = conds.get(o)
        lines.append(f"  - {o}" + (f" — {L['cond']}: {c}" if c else ""))
    if offers and not graph_ok:
        lines.append(f"  {L['graph_fail']}")
    if out.get("assumed_defaults"):
        lines.append(f"- {L['assumed']}: {_dump(out['assumed_defaults'])}")
    lines.append(f"\n_{L['est']}_")
    return "\n".join(lines)


_GUIDED_WRITE_INSTRUCTION = """Write ONLY the recommendation body for the staff member (do NOT include a "Recommendation:" heading).
Rules:
- Use ONLY the facts and retrieved documents below. Do not invent offers, conditions, numbers, or customer dialogue.
- Do NOT write sample scripts, dialogue, or any text inside quotation marks ("..."). Summarize communication advice in plain bullet points for the staff member.
- Recommend only offers from "eligible_offers". Number of offers to present: at most {limit} (risk level {risk}). If the limit is 0, say no discount is needed.
- Describe how an offer works ONLY if the retrieved documents say it; otherwise give just its name and say its details were not retrieved.
- Add one or two bullet points on how to talk to the customer, ONLY if the retrieved documents say how.
- Do not repeat the probability, the factors or the list of eligible offers (they are shown above).
- Reply in {language}. Be short."""


def _clean_guided_rec(rec: str) -> str:
    """Strip duplicate Recommendation headings and invented quoted scripts."""
    cleaned = re.sub(
        r"^\s*\*{0,2}(?:Recommendation|Recommendations|التوصية|التوصيات)\s*:?\*{0,2}\s*",
        "",
        rec,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r'\s*:\s*"[^"\n]*"', "", cleaned)
    cleaned = re.sub(r'"[^"\n]{15,}"', "", cleaned)
    return cleaned.strip()


def _guided_final(state, iteration, results, arabic, llm, finish):
    facts = _guided_facts(results, arabic, _previous_prediction(state))
    out = results[_last_ok_predict(results)]["output"]
    risk = str(out.get("risk_level", "")).strip()
    limit = _MAX_OFFERS_BY_RISK.get(risk.lower(), 2)
    docs = [{"source": x.get("source"), "text": x.get("text")}
            for r in results[_last_ok_predict(results) + 1:]
            if r["tool"] == "search_retention_docs" and r["output"].get("status") == "ok"
            for x in r["output"].get("results", [])]
    prompt = (_GUIDED_WRITE_INSTRUCTION.format(
                  limit=limit, risk=risk or "unknown",
                  language="Egyptian Arabic" if arabic else "English")
              + f"\n\nFACTS (from predict_churn / query_graph):\n{facts}\n\n"
                f"RETRIEVED DOCUMENTS (JSON):\n{_dump(docs) if docs else '(none retrieved)'}")
    ai, problem = _call_llm(llm, [_system_message(state)] + _plain_history(state["messages"])
                            + [HumanMessage(content=prompt)])
    rec = _clean_guided_rec(_text(ai.content)) if ai else ""
    if not rec:
        rec = ("مقدرتش أكتب التوصية النهائية؛ العروض المؤهَّل لها موجودة فوق."
               if arabic else
               "I could not write the recommendation; the eligible offers are listed above.")
    head = "**التوصية:**" if arabic else "**Recommendation:**"
    return finish(state, iteration, f"{facts}\n\n{head}\n{rec}", ACTION_FINAL,
                  reasoning="guided offline mode: tools ran in fixed order, LLM wrote the recommendation")



# ==========================================================================
# 7) The graph
# ==========================================================================
def _missing_followup_hint(results: list) -> Optional[str]:
    idx = [i for i, r in enumerate(results) if r["tool"] == "predict_churn" and r["output"].get("status") == "ok"]
    if not idx: return None
    out = results[idx[-1]]["output"]
    after = {r["tool"] for r in results[idx[-1] + 1:]}
    steps = []
    if "query_graph" not in after and out.get("plan"): steps.append("call query_graph(query_type=offers_for_plan, name=" + str(out["plan"]) + ")")
    if "search_retention_docs" not in after: steps.append("call search_retention_docs for offer details and communication guidelines")
    return ("[SYSTEM REMINDER] Do not write the final answer yet. First " + " AND ".join(steps) + ". Call the tool(s) now.") if steps else None

def build_graph(llm):
    """Compile the LangGraph workflow around a chat model (real ChatGroq or a fake)."""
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

        # ---- guided offline mode (Ollama only): fixed tool order after predict_churn
        if _guided_enabled():
            if not results:
                first = _guided_first_step(state, iteration, arabic, _finish)
                if first is not None:
                    return first
            next_calls = _guided_next_calls(results)
            if next_calls is not None:
                if not next_calls:
                    return _guided_final(state, iteration, results, arabic, llm, _finish)
                ai = AIMessage(
                    content="[guided offline mode] fixed tool order",
                    tool_calls=[{"name": n, "args": a, "type": "tool_call",
                                 "id": f"call_g{iteration}_{k}_{uuid.uuid4().hex[:6]}"}
                                for k, (n, a) in enumerate(next_calls)])
                return {"messages": [ai], "iteration": iteration, "action": ACTION_TOOL_CALL}

        # ---- iterations 1..4: the LLM may call tools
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
                retries += 1  # retry ONCE
                hint = ("[SYSTEM NOTICE] Your previous tool call was malformed "
                        f"({detail[:150]}). Call a tool again using the exact tool name and "
                        "valid JSON arguments from its schema, or answer in plain text.")
                continue
            text = _fallback_answer(results, arabic, f"{kind}: {detail}")
            return _finish(state, iteration, text, ACTION_FINAL,
                           reasoning=f"{kind}; gave a safe final answer",
                           extra={"malformed_retries": retries})

        if _is_ollama() and not ai.tool_calls and iteration < MAX_ITERATIONS - 1:
            fh = _missing_followup_hint(results)
            if fh:
                ai2, pr2 = _call_llm(llm_with_tools, [_system_message(state)] + list(messages) + [HumanMessage(content=fh)])
                if pr2 is None and ai2 is not None: ai = ai2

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
                    bad = _unsupported_values(tc["args"].get("features", {}), state)
                    if bad:
                        return _finish(state, iteration, _ask_unsupported(bad, arabic),
                                       ACTION_ASK_USER,
                                       reasoning=f"values not supported by the user message: {bad}",
                                       extra=extra)
            return {"messages": [ai], "iteration": iteration, "action": ACTION_TOOL_CALL, **extra}

        text = _text(ai.content).strip()
        if _guided_enabled() and not _ok_results(state):
            low = text.lower().lstrip()
            if re.search(r"[\u4e00-\u9fff]", text) or (("not related to customer churn" in low or "out of scope" in low) and not low.startswith(("i'm sorry", "sorry", "i cannot", "i can only", "عذراً", "آسف"))):
                text = ("عذراً، هذا السؤال خارج نطاق عملي. أستطيع المساعدة فقط في توقع مغادرة العملاء وعروض وسياسات الاحتفاظ بهم."
                        if arabic else
                        "I'm sorry, that question is out of scope. I can only help with customer churn prediction, retention offers, and retention policies.")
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
- `llm` is optional: tests pass a fake chat model; otherwise ChatGroq is used.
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