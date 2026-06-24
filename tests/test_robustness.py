import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    Conversation, Role, MockClient, GoalCompletion, VERDICT_SCHEMA,
)


def _convo():
    return (Conversation(id="t", metadata={"goal": "reset password"})
            .add(Role.USER, "I forgot my password")
            .add(Role.ASSISTANT, "I can reset it — check your email for a link."))


def test_verdict_schema_shape():
    assert VERDICT_SCHEMA["additionalProperties"] is False
    assert set(VERDICT_SCHEMA["required"]) == {"reasoning", "evidence", "score"}
    assert VERDICT_SCHEMA["properties"]["score"]["type"] == "integer"


def test_structured_path_used_when_available():
    # MockClient exposes complete_structured, so the judge takes the structured path.
    client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    assert hasattr(client, "complete_structured")
    v = GoalCompletion(client).judge(_convo())
    assert v.score == 0.8            # 4 / 5 normalized
    assert v.passed is True
    assert v.evidence == ["turn 1"]


def test_fallback_path_when_no_structured_method():
    # A client WITHOUT complete_structured must still work via the text path.
    class TextOnly:
        def __init__(self, payload):
            self._payload = payload
        def complete(self, system, prompt):
            return json.dumps(self._payload)

    client = TextOnly({"score": 2, "reasoning": "weak", "evidence": ["turn 1"]})
    assert not hasattr(client, "complete_structured")
    v = GoalCompletion(client).judge(_convo())
    assert v.score == 0.4            # 2 / 5 normalized
    assert v.passed is False
