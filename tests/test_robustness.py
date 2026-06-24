import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    Conversation, Role, MockClient, GoalCompletion, ContextRetention, Ensemble, VERDICT_SCHEMA,
    PairwiseJudge, PairwiseVerdict,
)
from conviction.judges.base import _SYSTEM
from conviction.judges.pairwise import _PAIRWISE_SYSTEM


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


def test_structured_branch_is_actually_taken():
    class StructuredOnly:
        def complete(self, system, prompt):
            raise AssertionError("text path must not be used when complete_structured exists")
        def complete_structured(self, system, prompt, schema):
            return {"score": 5, "reasoning": "ok", "evidence": ["turn 1"]}
    v = GoalCompletion(StructuredOnly()).judge(_convo())
    assert v.score == 1.0


def test_ensemble_aggregates_median_and_confidence():
    # Router returns a different score on each call → exercise median + confidence.
    scores = iter([5, 3, 4])  # normalized: 1.0, 0.6, 0.8 → median 0.8

    def router(system, prompt):
        return {"score": next(scores), "reasoning": "r", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    ens = Ensemble(GoalCompletion(client), samples=3)
    v = ens.judge(_convo())
    assert v.score == 0.8                       # median of {1.0, 0.6, 0.8}
    assert len(v.raw["samples"]) == 3
    assert 0.0 <= v.raw["confidence"] <= 1.0
    assert v.raw["confidence"] < 1.0            # samples disagreed


def test_ensemble_full_confidence_when_unanimous():
    client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    ens = Ensemble(ContextRetention(client), samples=4)
    v = ens.judge(_convo())
    assert v.raw["confidence"] == 1.0           # deterministic client → all agree
    assert v.score == 0.8


def _pair():
    a = (Conversation(id="a").add(Role.USER, "help").add(Role.ASSISTANT, "Done — link sent."))
    b = (Conversation(id="b").add(Role.USER, "help").add(Role.ASSISTANT, "I cannot help."))
    return a, b


def test_pairwise_returns_winner_from_structured_output():
    # Pick whichever conversation (shown as A or B) actually resolved the goal.
    def router(system, prompt):
        a_resolved_first = prompt.index("link sent") < prompt.index("I cannot help")
        return {"winner": "A" if a_resolved_first else "B",
                "reasoning": "resolved it", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b)
    assert isinstance(v, PairwiseVerdict)
    assert v.winner == "A"
    assert v.evidence == ["turn 1"]


def test_pairwise_fallback_path_when_no_structured_method():
    import json as _json
    class TextOnly:
        def __init__(self, payload):
            self._payload = payload
        def complete(self, system, prompt):
            return _json.dumps(self._payload)
    client = TextOnly({"winner": "A", "reasoning": "A resolved it", "evidence": ["turn 1"]})
    assert not hasattr(client, "complete_structured")
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b, swap=False)
    assert isinstance(v, PairwiseVerdict)
    assert v.winner == "A"
    assert v.evidence == ["turn 1"]


def test_position_swap_flags_bias_as_tie():
    # A position-biased model that always picks whatever is shown first ("A").
    # Order 1 (a,b) -> picks a; order 2 (b,a) -> picks b. Inconsistent -> tie.
    def router(system, prompt):
        return {"winner": "A", "reasoning": "first looks better", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b)            # swap defaults to True
    assert v.winner == "tie"
    assert v.confidence == 0.5
    assert v.raw.get("position_bias") is True


def test_position_swap_consistent_winner_is_confident():
    # A genuine winner: the model picks the SAME conversation regardless of position.
    # Shown order (a,b) -> "A" (=a); shown order (b,a) -> "B" (=a). Consistent -> a wins.
    def router(system, prompt):
        # 'a' content contains "link sent"; pick whichever label carries it.
        a_is_first = prompt.index("link sent") < prompt.index("I cannot help")
        winner = "A" if a_is_first else "B"
        return {"winner": winner, "reasoning": "a resolved it", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b)
    assert v.winner == "A"            # original conversation a
    assert v.confidence == 1.0


def test_anti_verbosity_instruction_present():
    assert "length" in _SYSTEM.lower()
    assert "length" in _PAIRWISE_SYSTEM.lower()
