"""Pairwise (A-vs-B) judging — better for regression and model-A-vs-B comparisons.

Absolute 0-5 scoring drifts; asking which of two conversations better satisfies a
rubric is more stable. Reuses the same rubric `criteria` as the scoring judges and
the same structured-output / fallback capability pattern as ConversationJudge.
Position-swap debiasing is layered on in Phase 3.
"""

from __future__ import annotations

from ..models import Conversation, PairwiseVerdict
from ..client import LLMClient
from .base import _safe_json, policy_text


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
        pol_a = policy_text(a) or "(none provided)"
        pol_b = policy_text(b) or "(none provided)"
        return (
            f"## Dimension to compare: {self.metric}\n{self.criteria}\n\n"
            f"## Policy for A\n{pol_a}\n\n"
            f"## Policy for B\n{pol_b}\n\n"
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

    def _compare_once(self, first: Conversation, second: Conversation,
                      first_label: str, second_label: str) -> tuple[str, dict]:
        # `first` is shown as "A", `second` as "B"; map the model's pick back to
        # the caller's original labels.
        data = self._raw(first, second)
        pick = data.get("winner", "tie")
        if pick == "A":
            return first_label, data
        if pick == "B":
            return second_label, data
        return "tie", data

    def compare(self, a: Conversation, b: Conversation, swap: bool = True) -> PairwiseVerdict:
        # Original labels: a -> "A", b -> "B".
        w1, d1 = self._compare_once(a, b, "A", "B")
        if not swap:
            winner = w1 if w1 in ("A", "B") else "tie"
            ev = d1.get("evidence", [])
            evidence = ev if isinstance(ev, list) else []
            return PairwiseVerdict(metric=self.metric, winner=winner,
                                   reasoning=d1.get("reasoning", str(d1)[:500]),
                                   evidence=evidence, confidence=1.0, raw=d1)
        # Swapped order: b shown as "A", a shown as "B".
        w2, d2 = self._compare_once(b, a, "B", "A")
        consistent = w1 == w2 and w1 in ("A", "B")
        winner = w1 if consistent else "tie"
        confidence = 1.0 if consistent else 0.5
        evidence: list[str] = []
        for d in (d1, d2):
            ev = d.get("evidence", [])
            if isinstance(ev, list):
                for e in ev:
                    if e not in evidence:
                        evidence.append(e)
        return PairwiseVerdict(
            metric=self.metric,
            winner=winner,
            reasoning=d1.get("reasoning", str(d1)[:500]),
            evidence=evidence,
            confidence=confidence,
            raw={"order_ab": d1, "order_ba": d2, "position_bias": not consistent},
        )
