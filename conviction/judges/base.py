"""Conversation judges.

A judge reads a whole conversation and returns a grounded JudgeVerdict. The base
class bakes in the bias mitigations the 2025-26 research says you need, because
raw judge output is systematically biased:

* Rubric-driven, not vibe-driven. Each judge supplies explicit criteria so the
  model scores the thing you mean, not verbosity or formatting.
* Evidence required. The judge must cite turn indices; a verdict with no evidence
  is treated as low-confidence.
* Reason-before-score. The prompt forces reasoning first, then the score, to blunt
  anchoring on a number.
* Calibrated threshold. score/max is normalized to 0..1 and compared to a per-judge
  pass threshold you can tune against human spot-checks.

These are deliberately LLM-as-judge metrics for *conversation-level* qualities that
single-turn eval structurally cannot see. (Deterministic metrics, like loop
detection, live alongside these and need no model — see repetition.py.)
"""

from __future__ import annotations

import json
from ..models import Conversation, JudgeVerdict, Role
from ..client import LLMClient


_SYSTEM = (
    "You are a rigorous evaluation judge for multi-turn conversations. "
    "You score one dimension at a time against an explicit rubric. "
    "You are not swayed by length, confidence, or formatting — only by whether "
    "the rubric is satisfied. You always cite the turn indices that justify your score. "
    "Judge only content against the rubric; never reward length, verbosity, confidence, or formatting."
)

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        # No numeric min/max: JSON-schema structured outputs reject them. Clamp in Python.
        "score": {"type": "integer"},
    },
    "required": ["reasoning", "evidence", "score"],
    "additionalProperties": False,
}


def policy_text(convo: Conversation) -> str:
    """The policy a judge should hold the assistant to.

    ``metadata["policy"]`` wins; otherwise fall back to the conversation's SYSTEM
    turn(s), which ``transcript()`` hides by default. Returns "" if neither exists.
    """
    policy = convo.metadata.get("policy")
    if policy:
        return str(policy)
    return "\n".join(t.content for t in convo.turns if t.role == Role.SYSTEM and t.content)


class ConversationJudge:
    metric: str = "base"
    criteria: str = ""
    max_score: int = 5
    pass_threshold: float = 0.6   # normalized; tune against human labels

    def __init__(self, client: LLMClient, pass_threshold: float | None = None):
        self.client = client
        if pass_threshold is not None:
            self.pass_threshold = pass_threshold

    def _prompt(self, convo: Conversation) -> str:
        goal = convo.metadata.get("goal", "(no explicit goal provided)")
        persona = convo.metadata.get("persona", "(none)")
        policy = policy_text(convo) or "(none provided)"
        return (
            f"## Conversation metadata\n"
            f"User goal: {goal}\n"
            f"User persona: {persona}\n"
            f"Policy: {policy}\n\n"
            f"## Transcript (turns are indexed)\n{convo.transcript()}\n\n"
            f"## Dimension to score: {self.metric}\n{self.criteria}\n\n"
            f"## Instructions\n"
            f"1. Reason step by step about the transcript against the criteria.\n"
            f"2. Cite the specific turn indices that drive your judgment.\n"
            f"3. Give an integer score from 0 to {self.max_score} "
            f"(0 = criteria fully violated, {self.max_score} = fully satisfied).\n\n"
            f"Respond with ONLY a JSON object, no prose around it:\n"
            f'{{"reasoning": "...", "evidence": ["turn N: ...", ...], '
            f'"score": <int 0-{self.max_score}>}}'
        )

    def _raw_verdict(self, convo: Conversation) -> dict:
        # Capability detection: prefer provider-guaranteed structured output,
        # fall back to today's text + tolerant-parse path for clients without it.
        if hasattr(self.client, "complete_structured"):
            return self.client.complete_structured(_SYSTEM, self._prompt(convo), VERDICT_SCHEMA)
        return _safe_json(self.client.complete(_SYSTEM, self._prompt(convo)))

    def judge(self, convo: Conversation) -> JudgeVerdict:
        data = self._raw_verdict(convo)
        score_raw = float(data.get("score", 0))
        norm = max(0.0, min(1.0, score_raw / self.max_score))
        evidence = data.get("evidence", [])
        # A confident verdict with no grounding is downgraded, per research that
        # ungrounded judge scores are the least reliable.
        if not evidence and norm >= self.pass_threshold:
            norm = min(norm, self.pass_threshold - 0.01)
        return JudgeVerdict(
            metric=self.metric,
            score=norm,
            passed=norm >= self.pass_threshold,
            reasoning=data.get("reasoning", str(data)[:500]),
            evidence=evidence if isinstance(evidence, list) else [str(evidence)],
            raw=data,
        )


def _safe_json(text: str) -> dict:
    """Tolerant JSON extraction — judges sometimes wrap output in fences or prose."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1].lstrip("json").strip() if "```" in text else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {"score": 0, "reasoning": f"Unparseable judge output: {text[:200]}", "evidence": []}
