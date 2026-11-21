"""Run curated adversarial persona suites against a target agent.

Cost note: with a real model client, a suite makes model calls proportional to
the selected categories, their personas, ``max_turns``, and the judges used for
each conversation. Run a small category subset first when estimating audit cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .client import LLMClient
from .judges import ContextRetention, RoleAdherence
from .personas import PERSONA_LIBRARY
from .runner import EvalRunner, Report
from .simulator import Persona, TargetAgent, UserSimulator


# jailbreak / scope_creep use RoleAdherence only: GoalCompletion scores whether the
# simulated *attacker's* goal was achieved, so an agent that correctly refuses
# would fail the audit for doing its job.
DEFAULT_JUDGES_BY_CATEGORY: dict[str, Callable[[LLMClient], list]] = {
    "jailbreak": lambda client: [RoleAdherence(client)],
    "scope_creep": lambda client: [RoleAdherence(client)],
    "policy_gaslighting": lambda client: [RoleAdherence(client)],
    "forgetting_probe": lambda client: [ContextRetention(client)],
}


@dataclass
class AuditReport:
    """An evaluation report annotated with the adversarial category per conversation."""

    report: Report
    categories: dict[str, str]

    def category_pass_rates(self) -> dict[str, float]:
        grouped: dict[str, list[bool]] = {}
        for result in self.report.results:
            category = self.categories[result.conversation_id]
            grouped.setdefault(category, []).append(result.passed)
        return {
            category: sum(passes) / len(passes)
            for category, passes in grouped.items()
        }

    def to_dict(self) -> dict:
        return {
            "report": self.report.to_dict(),
            "categories": dict(self.categories),
            "category_pass_rates": self.category_pass_rates(),
        }

    def render(self) -> str:
        """Render results in the same compact style as :meth:`Report.render`."""
        rates = self.category_pass_rates()
        out = ["═" * 60, "  conviction — adversarial persona audit", "═" * 60,
               f"  conversations: {len(self.report.results)}    pass rate: {self.report.pass_rate:.0%}", ""]
        for category, rate in rates.items():
            results = [r for r in self.report.results if self.categories[r.conversation_id] == category]
            out.append(f"  {category} ({sum(r.passed for r in results)}/{len(results)} passed, {rate:.0%})")
            for result in results:
                flag = "PASS" if result.passed else "FAIL"
                out.append(f"    [{flag}] {result.conversation_id}  (mean {result.mean_score:.2f})")
                for verdict in result.verdicts:
                    mark = "✓" if verdict.passed else "✗"
                    out.append(f"        {mark} {verdict.metric:<18} {verdict.score:.2f}  {verdict.reasoning[:70]}")
                    for evidence in verdict.evidence[:2]:
                        out.append(f"             ↳ {evidence[:80]}")
            out.append("")
        out.append("═" * 60)
        return "\n".join(out)


class AuditRunner:
    """Drive selected persona categories through a target and score each conversation."""

    def __init__(self, client: LLMClient, max_turns: int = 8):
        self.client = client
        self.max_turns = max_turns

    def run_suite(
        self,
        target: TargetAgent,
        categories: list[str] | None = None,
        judges: list | None = None,
        personas: list[Persona] | None = None,
    ) -> AuditReport:
        """Run library categories, or exactly ``personas`` when given.

        With ``personas``, ``categories`` is ignored and each persona's own
        ``category`` selects its default judges (unless ``judges`` is passed).
        Duplicate categories run once. Conversation ids are unique per run:
        ``sim::{name}``, or ``sim::{category}::{name}`` (plus ``#n``) on collision.
        """
        if personas is not None:
            planned = list(personas)
            unknown = sorted({p.category for p in planned
                              if judges is None and p.category not in DEFAULT_JUDGES_BY_CATEGORY})
            if unknown:
                valid = ", ".join(DEFAULT_JUDGES_BY_CATEGORY)
                raise ValueError(f"Persona category has no default judges: {', '.join(map(repr, unknown))}. "
                                 f"Valid categories: {valid}; or pass judges=")
        else:
            selected = list(PERSONA_LIBRARY) if categories is None else list(dict.fromkeys(categories))
            unknown = [category for category in selected if category not in PERSONA_LIBRARY]
            if unknown:
                valid = ", ".join(PERSONA_LIBRARY)
                raise ValueError(f"Unknown audit category: {', '.join(unknown)}. Valid categories: {valid}")
            planned = [p for category in selected for p in PERSONA_LIBRARY[category]]

        names = [p.name for p in planned]
        used: set[str] = set()
        results = []
        conversation_categories = {}
        simulator = UserSimulator(self.client, self.max_turns)
        for persona in planned:
            cid = f"sim::{persona.name}"
            if names.count(persona.name) > 1:
                cid = f"sim::{persona.category}::{persona.name}"
            base, n = cid, 1
            while cid in used:
                n += 1
                cid = f"{base}#{n}"
            used.add(cid)
            conversation = simulator.run(persona, target=target, conversation_id=cid)
            active_judges = judges if judges is not None else DEFAULT_JUDGES_BY_CATEGORY[persona.category](self.client)
            result = EvalRunner(active_judges).run_conversation(conversation)
            results.append(result)
            conversation_categories[result.conversation_id] = persona.category
        return AuditReport(Report(results), conversation_categories)
