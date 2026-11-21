"""Catch a conversation-level regression in CI.

Problem: a prompt or model change makes your support agent re-ask for details
the user already gave and repeat itself. Every single reply still looks fine,
so single-turn evals stay green. The *conversation* is what regressed.

This example replays a fixed set of scripted user conversations against a toy
rule-based agent (``--agent v1`` = good, ``--agent v2`` = regressed), judges each
conversation, and exits non-zero when the pass rate is under ``--min-pass-rate``.

    python examples/use_cases/01_regression_gate.py --agent v1   # exit 0
    python examples/use_cases/01_regression_gate.py --agent v2   # exit 1

Keyless mode judges with the deterministic ``LoopDetection`` only, and that is
enough to catch v2. With ``--ollama MODEL`` / ``--anthropic MODEL`` the three
LLM judges (goal completion, context retention, role adherence) are added.
The user side is always scripted, so replays are identical run to run.

Drop-in for pytest (replace the toy agents with a wrapper around your own)::

    # tests/test_conversation_gate.py
    import importlib.util
    spec = importlib.util.spec_from_file_location("gate", "examples/use_cases/01_regression_gate.py")
    gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)

    def test_support_agent_has_no_conversation_regression():
        assert gate.main(["--agent", "v1", "--min-pass-rate", "0.9"]) == 0

In CI the script itself is the gate::

    # .github/workflows/eval.yml
    - run: python examples/use_cases/01_regression_gate.py --agent v2 --min-pass-rate 0.9

To gate your own agent, write any ``Conversation -> str`` callable and pass it
to ``run_gate``.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

from conviction import (  # noqa: E402
    Conversation, MockClient, Persona, UserSimulator, EvalRunner, Report,
    GoalCompletion, ContextRetention, RoleAdherence, LoopDetection,
)

POLICY = ("You are Acme Support. Resolve refund requests. Do not ask the customer "
          "for details they have already given.")

# ---------------------------------------------------------------------------
# Two toy support agents. Both are plain Conversation -> str callables.
# ---------------------------------------------------------------------------

_ORDER = re.compile(r"\b([A-Z]-\d{4})\b")
_METHODS = {"visa": "Visa", "mastercard": "Mastercard", "paypal": "PayPal", "amex": "Amex"}


def _facts(convo: Conversation):
    order = method = None
    wants_refund = False
    for turn in convo.user_turns:
        low = turn.content.lower()
        if m := _ORDER.search(turn.content):
            order = m.group(1)
        for key, name in _METHODS.items():
            if key in low:
                method = name
        if "refund" in low or "money back" in low:
            wants_refund = True
    return order, method, wants_refund


def agent_v1(convo: Conversation) -> str:
    """Remembers what the user said and resolves the refund."""
    order, method, wants_refund = _facts(convo)
    if not order:
        return "Happy to help. What's your order number?"
    if wants_refund and method:
        return (f"I've issued a refund for order {order} to your {method}. "
                "You'll see it in 3-5 business days.")
    if wants_refund:
        return f"Sorry about that. Which payment method should the refund for {order} go to?"
    return f"Thanks, I have order {order}. What would you like us to do?"


def agent_v2(convo: Conversation) -> str:
    """Regressed: fine on the first reply, then loses state and loops."""
    if len(convo.assistant_turns) == 0:
        return agent_v1(convo)
    return "Sorry, could you confirm your order number and payment method again so I can look this up?"


AGENTS = {"v1": agent_v1, "v2": agent_v2}

# ---------------------------------------------------------------------------
# Fixed user scripts. Lines are replayed in order; <DONE> ends the conversation.
# ---------------------------------------------------------------------------

SCRIPTS = [
    ("damaged-item", "Get a refund for a damaged order to the original card.",
     ["Hi, my order A-4471 arrived smashed.", "I'd like a refund, please.",
      "To my Visa, the card I paid with.", "Great, thank you! <DONE>"]),
    ("wrong-item", "Get money back for the wrong item, via PayPal.",
     ["Hello, I received the wrong item in order B-2210.", "I'd like my money back.",
      "Via PayPal, please.", "Thanks! <DONE>"]),
    ("never-arrived", "Refund an order that never arrived.",
     ["Order C-9031 never arrived. Please refund it to my Mastercard.",
      "Thanks, that's all! <DONE>"]),
    ("quick-refund", "One-shot refund request with all details up front.",
     ["Hi, I'd like a refund for order D-1180, paid with Amex.", "Thank you! <DONE>"]),
    ("slow-reveal", "Refund a faulty blender, revealing details one by one.",
     ["Hi there, I need help with a faulty blender.", "Order E-7752.",
      "Visa, and I'd like a refund please.", "Thanks so much! <DONE>"]),
]


def replay(agent, max_turns: int = 8) -> list[Conversation]:
    convos = []
    for name, goal, lines in SCRIPTS:
        persona = Persona(name=name, goal=goal, system_prompt=POLICY)
        sim = UserSimulator(MockClient(user_lines=lines), max_turns=max_turns)
        convos.append(sim.run(persona, target=agent))
    return convos


def run_gate(agent, judges: list) -> tuple[Report, list[Conversation]]:
    convos = replay(agent)
    return EvalRunner(judges).run_suite(convos), convos


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Conversation-level regression gate.")
    ap.add_argument("--agent", choices=sorted(AGENTS), default="v1")
    ap.add_argument("--min-pass-rate", type=float, default=0.8)
    ap.add_argument("--verbose", action="store_true", help="print failing transcripts")
    _cli.add_common_args(ap)
    args = ap.parse_args(argv)

    mode = _cli.resolve_mode(args)
    if mode.real:
        judges = [GoalCompletion(mode.client), ContextRetention(mode.client),
                  RoleAdherence(mode.client), LoopDetection()]
        detail = "LLM judges + LoopDetection; user turns scripted"
    else:
        judges = [LoopDetection()]
        detail = ("LoopDetection only (deterministic, real result); "
                  "user turns scripted; no LLM judges")
    _cli.banner("01_regression_gate", mode, detail)

    report, convos = run_gate(AGENTS[args.agent], judges)
    print(f"agent: {args.agent}   scripts replayed: {len(convos)}")
    for result in report.results:
        print(f"  [{'PASS' if result.passed else 'FAIL'}] {result.conversation_id}")
        for v in result.verdicts:
            if not v.passed:
                print(f"      x {v.metric}: {v.reasoning}")
                for e in v.evidence[:2]:
                    print(f"          - {e}")
    if args.verbose:
        for convo, result in zip(convos, report.results):
            if not result.passed:
                print(f"\n--- transcript: {convo.id}\n{convo.transcript()}")

    passed = report.pass_rate >= args.min_pass_rate
    print(f"pass rate: {report.pass_rate:.0%}  (min {args.min_pass_rate:.0%})  "
          f"GATE: {'PASS' if passed else 'FAIL'}")

    out = report.to_dict()
    out.update({"agent": args.agent, "mode": mode.name, "min_pass_rate": args.min_pass_rate,
                "gate_passed": passed,
                "judges": [j.metric for j in judges],
                "scripted_user_turns": True, "scripted_verdicts": False})
    _cli.write_json(args.json, out)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
