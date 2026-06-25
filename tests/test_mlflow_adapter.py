import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from conviction.models import Conversation, Role
from conviction.integrations.mlflow import (
    conversation_to_messages,
    messages_to_conversation,
)


def _convo():
    return (Conversation(id="c", metadata={"goal": "reset password"})
            .add(Role.SYSTEM, "You are support.")
            .add(Role.USER, "I forgot my password")
            .add(Role.ASSISTANT, "I can reset it — check your email."))


def test_conversation_to_messages_excludes_system_by_default():
    msgs = conversation_to_messages(_convo())
    assert msgs == [
        {"role": "user", "content": "I forgot my password"},
        {"role": "assistant", "content": "I can reset it — check your email."},
    ]


def test_conversation_to_messages_can_include_system():
    msgs = conversation_to_messages(_convo(), include_system=True)
    assert msgs[0] == {"role": "system", "content": "You are support."}
    assert len(msgs) == 3


def test_messages_to_conversation_roundtrip_preserves_role_content_order():
    msgs = conversation_to_messages(_convo())              # non-system turns
    convo = messages_to_conversation(msgs, id="x", metadata={"goal": "g"})
    assert convo.id == "x"
    assert convo.metadata == {"goal": "g"}
    assert conversation_to_messages(convo) == msgs          # lossless round-trip


def test_importing_conviction_core_does_not_load_mlflow():
    # Guard invariant: the core must never import mlflow.
    for mod in [m for m in sys.modules if m == "mlflow" or m.startswith("mlflow.")]:
        del sys.modules[mod]
    import importlib
    import conviction
    importlib.reload(conviction)
    assert "mlflow" not in sys.modules


def test_trace_to_conversation_extracts_chat_messages():
    mlflow = pytest.importorskip("mlflow")
    from conviction.integrations.mlflow import trace_to_conversation

    with mlflow.start_span(name="chat") as span:
        span.set_inputs({"messages": [{"role": "user", "content": "hi"}]})
        span.set_outputs("hello there")
        trace_id = span.trace_id

    trace = mlflow.get_trace(trace_id)
    convo = trace_to_conversation(trace)
    msgs = conversation_to_messages(convo)
    assert msgs == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello there"},
    ]
