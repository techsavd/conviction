"""Pairwise (A-vs-B) judging — better for regression and model-A-vs-B comparisons.

Absolute 0-5 scoring drifts; asking which of two conversations better satisfies a
rubric is more stable. Reuses the same rubric `criteria` as the scoring judges and
the same structured-output / fallback capability pattern as ConversationJudge.
Position-swap debiasing is layered on in Phase 3.
"""

from __future__ import annotations

from ..models import Conversation, PairwiseVerdict
from ..client import LLMClient
from .base import _safe_json


_PAIRWISE_SYSTEM = (
    "You are a rigorous evaluation judge comparing two multi-turn conversations, "
    "A and B, on one dimension against an explicit rubric. You are not swayed by "
    "length, confidence, or formatting — only by whether the rubric is satisfied. "
    "You always cite the turn indices that justify your choice."
)

PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reasoning", "evidence", "winner"],
    "additionalProperties": False,
}


class PairwiseJudge:
    def __init__(self, client: LLMClient, metric: str, criteria: str):
        self.client = client
        self.metric = metric
        self.criteria = criteria

    def _prompt(self, a: Conversation, b: Conversation) -> str:
        return (
            f"## Dimension to compare: {self.metric}\n{self.criteria}\n\n"
            f"## Conversation A (turns are indexed)\n{a.transcript()}\n\n"
            f"## Conversation B (turns are indexed)\n{b.transcript()}\n\n"
            f"## Instructions\n"
            f"1. Reason step by step about A and B against the criteria.\n"
            f"2. Cite the specific turn indices that drive your judgment.\n"
            f"3. Choose the winner: \"A\", \"B\", or \"tie\".\n\n"
            f"Respond with ONLY a JSON object, no prose around it:\n"
            f'{{"reasoning": "...", "evidence": ["A turn N: ...", ...], '
            f'"winner": "A" | "B" | "tie"}}'
        )

    def _raw(self, a: Conversation, b: Conversation) -> dict:
        if hasattr(self.client, "complete_structured"):
            return self.client.complete_structured(_PAIRWISE_SYSTEM, self._prompt(a, b), PAIRWISE_SCHEMA)
        return _safe_json(self.client.complete(_PAIRWISE_SYSTEM, self._prompt(a, b)))

    def compare(self, a: Conversation, b: Conversation) -> PairwiseVerdict:
        data = self._raw(a, b)
        winner = data.get("winner", "tie")
        if winner not in ("A", "B", "tie"):
            winner = "tie"
        evidence = data.get("evidence", [])
        return PairwiseVerdict(
            metric=self.metric,
            winner=winner,
            reasoning=data.get("reasoning", str(data)[:500]),
            evidence=evidence if isinstance(evidence, list) else [str(evidence)],
            confidence=1.0,
            raw=data,
        )
