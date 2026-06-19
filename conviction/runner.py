"""Run judges over conversations and aggregate the verdicts.

Same code path serves both modes the question forked on:
  * offline  -> EvalRunner.run_suite(load goldens)  -> gate in CI
  * online   -> EvalRunner.run_conversation(live trace) -> alert on drift/loops
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from .models import Conversation, JudgeVerdict


@dataclass
class ConversationResult:
    conversation_id: str
    verdicts: list[JudgeVerdict] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(v.passed for v in self.verdicts)

    @property
    def mean_score(self) -> float:
        return sum(v.score for v in self.verdicts) / len(self.verdicts) if self.verdicts else 0.0

    def to_dict(self) -> dict:
        return {"conversation_id": self.conversation_id, "passed": self.passed,
                "mean_score": round(self.mean_score, 3),
                "verdicts": [v.to_dict() for v in self.verdicts]}


@dataclass
class Report:
    results: list[ConversationResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    def metric_means(self) -> dict[str, float]:
        sums: dict[str, list[float]] = {}
        for r in self.results:
            for v in r.verdicts:
                sums.setdefault(v.metric, []).append(v.score)
        return {m: round(sum(xs) / len(xs), 3) for m, xs in sums.items()}

    def to_dict(self) -> dict:
        return {"pass_rate": round(self.pass_rate, 3), "metric_means": self.metric_means(),
                "results": [r.to_dict() for r in self.results]}

    def render(self) -> str:
        out = ["═" * 60, "  conviction — conversation eval report", "═" * 60,
               f"  conversations: {len(self.results)}    pass rate: {self.pass_rate:.0%}", ""]
        out.append("  metric means (0..1):")
        for m, s in self.metric_means().items():
            bar = "█" * int(s * 20)
            out.append(f"    {m:<20} {s:>5.2f}  {bar}")
        out.append("")
        for r in self.results:
            flag = "PASS" if r.passed else "FAIL"
            out.append(f"  [{flag}] {r.conversation_id}  (mean {r.mean_score:.2f})")
            for v in r.verdicts:
                mark = "✓" if v.passed else "✗"
                out.append(f"      {mark} {v.metric:<18} {v.score:.2f}  {v.reasoning[:70]}")
                for e in v.evidence[:2]:
                    out.append(f"           ↳ {e[:80]}")
        out.append("═" * 60)
        return "\n".join(out)


class EvalRunner:
    def __init__(self, judges: list):
        # judges is a list of already-constructed judge instances
        self.judges = judges

    def run_conversation(self, convo: Conversation) -> ConversationResult:
        cid = convo.id or "conversation"
        return ConversationResult(cid, [j.judge(convo) for j in self.judges])

    def run_suite(self, conversations: list[Conversation]) -> Report:
        return Report([self.run_conversation(c) for c in conversations])

    def load_goldens(self, paths: list[str]) -> list[Conversation]:
        return [Conversation.load(p) for p in paths]
