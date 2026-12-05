"""A scripted fake chat model for the agent tests - NO real LLM calls (owner: Nada).

FakeLLM(script) returns the scripted items one by one, in order. An item can be:
  * an AIMessage            -> returned as is
  * an Exception            -> raised (simulates a provider error)
  * a callable(messages)    -> called with the prompt, must return AIMessage/Exception
When the script is exhausted the optional `default(bound, messages)` is used,
otherwise a marker answer is returned and `exhausted` becomes True.

llm.calls[i] = {"bound": True/False, "messages": [...]}
  bound=True  -> the call came from llm.bind_tools(...) (tools allowed)
  bound=False -> plain llm.invoke (iteration 5 = forced final answer, NO tools)
"""
import uuid

from langchain_core.messages import AIMessage


def ai_text(text):
    return AIMessage(content=text)


def tool_call(tool, /, **args):
    """tool_call("query_graph", query_type=..., name=...) - `tool` is positional-only so a
    tool argument called `name` does not clash with it."""
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args,
                                              "id": f"call_{uuid.uuid4().hex[:8]}",
                                              "type": "tool_call"}])


class _Bound:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, messages, **kwargs):
        return self.parent._respond(True, messages)


class FakeLLM:
    def __init__(self, script=(), default=None):
        self.script = list(script)
        self.default = default
        self.calls = []
        self.exhausted = False
        self.bound_with = None  # names of the tools passed to bind_tools()

    def bind_tools(self, tools, **kwargs):
        self.bound_with = [t.name for t in tools]
        return _Bound(self)

    def invoke(self, messages, **kwargs):
        return self._respond(False, messages)

    def _respond(self, bound, messages):
        self.calls.append({"bound": bound, "messages": list(messages)})
        if self.script:
            item = self.script.pop(0)
        elif self.default is not None:
            item = self.default(bound, messages)
        else:
            self.exhausted = True
            return AIMessage(content="SCRIPT EXHAUSTED")
        if callable(item) and not isinstance(item, (AIMessage, Exception)):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def bound_calls(self):
        return [c for c in self.calls if c["bound"]]

    @property
    def unbound_calls(self):
        return [c for c in self.calls if not c["bound"]]
