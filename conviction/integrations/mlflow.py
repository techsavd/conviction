"""MLflow interop for conviction (optional — requires `pip install conviction[mlflow]`).

This module is NEVER imported by conviction's core. `mlflow` is imported lazily inside
the functions that touch it, so the pure conversion helpers here import and run with
only the stdlib installed.
"""

from __future__ import annotations

from ..models import Conversation, Role


def conversation_to_messages(convo: Conversation, include_system: bool = False) -> list[dict]:
    """Render a Conversation as MLflow chat messages: [{"role", "content"}, ...]."""
    out = []
    for t in convo.turns:
        if t.role == Role.SYSTEM and not include_system:
            continue
        out.append({"role": t.role.value, "content": t.content})
    return out


def messages_to_conversation(messages: list[dict], *, id: str | None = None,
                             metadata: dict | None = None) -> Conversation:
    """Inverse of conversation_to_messages. Unknown roles raise via Role(<str>)."""
    convo = Conversation(id=id, metadata=dict(metadata or {}))
    for m in messages:
        convo.add(Role(m["role"]), m.get("content", ""))
    return convo


def _output_text(outputs) -> str:
    """Best-effort extraction of assistant text from a span's outputs."""
    if outputs is None:
        return ""
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, dict):
        if isinstance(outputs.get("content"), str):
            return outputs["content"]
        # OpenAI-style chat completion shape
        choices = outputs.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            if isinstance(msg.get("content"), str):
                return msg["content"]
    return str(outputs)


def trace_to_conversation(trace, *, id: str | None = None,
                          metadata: dict | None = None) -> Conversation:
    """Reconstruct a Conversation from an MLflow Trace.

    Walks `trace.data.spans` for the last span whose `inputs` carries a `messages`
    list (a chat/LLM span), uses those as the conversation, and appends the span's
    `outputs` as a final assistant turn. Raises ValueError if no chat messages found.
    """
    import mlflow  # noqa: F401  (the trace is an mlflow entity; ensures the dep is present)

    spans = list(getattr(trace.data, "spans", None) or [])
    messages = None
    final_output = None
    for span in spans:
        ins = getattr(span, "inputs", None)
        if isinstance(ins, dict) and isinstance(ins.get("messages"), list):
            messages = ins["messages"]
            final_output = getattr(span, "outputs", None)
    if messages is None:
        raise ValueError("trace contains no chat messages to convert")
    convo = messages_to_conversation(messages, id=id, metadata=metadata or {})
    text = _output_text(final_output)
    if text:
        convo.add(Role.ASSISTANT, text)
    return convo
