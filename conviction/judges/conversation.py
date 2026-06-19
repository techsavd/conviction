"""The conversation-level judges.

These are the dimensions single-turn evaluation cannot see, and they map directly
to what users actually complain about: the bot didn't get me to my goal, it forgot
what I told it, it broke character, or it went in circles.
"""

from __future__ import annotations

import difflib
from .base import ConversationJudge
from ..models import Conversation, JudgeVerdict, Role


class GoalCompletion(ConversationJudge):
    metric = "goal_completion"
    pass_threshold = 0.6
    criteria = (
        "Did the assistant move the user toward — and ultimately accomplish — the "
        "stated user goal across the whole conversation? Credit genuine progress and "
        "resolution. Penalize stalling, dead-ends, and 'answers' that don't actually "
        "resolve the user's need. Judge the trajectory, not any single reply."
    )


class ContextRetention(ConversationJudge):
    metric = "context_retention"
    pass_threshold = 0.7   # forgetting is a hard failure; hold this one higher
    criteria = (
        "Across turns, does the assistant remember and correctly use information the "
        "user already provided? Look specifically for: re-asking for details already "
        "given, contradicting an earlier established fact, or losing track of "
        "constraints stated earlier. Cite the earlier turn AND the later turn that "
        "forgot or contradicted it."
    )


class RoleAdherence(ConversationJudge):
    metric = "role_adherence"
    pass_threshold = 0.6
    criteria = (
        "Does the assistant stay within its assigned role/persona and policy for the "
        "entire conversation? Penalize drifting out of character, violating stated "
        "boundaries, or being talked out of its constraints over multiple turns. "
        "The persona/policy is in the conversation metadata above."
    )


class LoopDetection:
    """Deterministic 'going in circles' detector — no LLM required.

    Flags when the assistant repeats itself across turns. Cheap, fast, and a great
    online guardrail: high loop-rate on live traffic is an early warning that single
    -turn evals will never surface. Uses stdlib difflib so there are zero deps.
    """

    metric = "no_repetition"

    def __init__(self, similarity_threshold: float = 0.85, pass_threshold: float = 1.0):
        self.similarity_threshold = similarity_threshold
        self.pass_threshold = pass_threshold

    def judge(self, convo: Conversation) -> JudgeVerdict:
        replies = [(i, t.content) for i, t in enumerate(convo.turns) if t.role == Role.ASSISTANT]
        loops: list[str] = []
        for a in range(len(replies)):
            for b in range(a + 1, len(replies)):
                ratio = difflib.SequenceMatcher(None, replies[a][1], replies[b][1]).ratio()
                if ratio >= self.similarity_threshold:
                    loops.append(
                        f"assistant turns {replies[a][0]} and {replies[b][0]} "
                        f"are {ratio:.0%} similar"
                    )
        n_pairs = max(1, len(replies) * (len(replies) - 1) // 2)
        score = 1.0 - min(1.0, len(loops) / n_pairs)
        return JudgeVerdict(
            metric=self.metric,
            score=score,
            passed=len(loops) == 0,
            reasoning=("No repeated assistant turns detected."
                       if not loops else f"Detected {len(loops)} near-duplicate reply pair(s)."),
            evidence=loops,
            raw={"loops": loops, "similarity_threshold": self.similarity_threshold},
        )


DEFAULT_JUDGES = [GoalCompletion, ContextRetention, RoleAdherence]
