"""Quickstart — runs with NO api key (uses MockClient) so you can see the shape.

    python examples/quickstart.py

To run for real, swap MockClient for AnthropicClient (see the bottom of this file)
and export ANTHROPIC_API_KEY.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    Conversation, MockClient, EvalRunner, UserSimulator, Persona,
    GoalCompletion, ContextRetention, RoleAdherence, LoopDetection,
)

HERE = os.path.dirname(__file__)


def build_judges(client):
    # LoopDetection is deterministic (no client); the rest are LLM judges.
    return [
        GoalCompletion(client),
        ContextRetention(client),
        RoleAdherence(client),
        LoopDetection(),
    ]


def demo_offline():
    print("\n>>> OFFLINE: judging a golden conversation\n")
    # A mock judge that 'notices' the forgetting + store-credit failures.
    client = MockClient(verdict={
        "score": 2, "reasoning": "Assistant re-asked for the order number and payment "
        "method already given, and pushed store credit despite an explicit Visa request.",
        "evidence": ["turn 1 vs turn 2", "turn 3 vs turn 5", "turn 7 vs turn 8"],
    })
    convo = Conversation.load(os.path.join(HERE, "goldens", "support_refund.json"))
    report = EvalRunner(build_judges(client)).run_suite([convo])
    print(report.render())


def demo_simulate():
    print("\n>>> ONLINE/SYNTHETIC: simulator drives a (mock) target agent\n")
    # Scripted user + scripted target so it runs without a model.
    user = MockClient(user_lines=[
        "Hi, I need to reset my password.",
        "I don't have access to that email anymore.",
        "Okay, the backup email is sam@work.com. <DONE>",
    ])
    target_replies = iter([
        "Happy to help — I'll send a reset link to your email on file.",
        "No problem, is there a backup email we can use?",
        "Done — a reset link is on its way to sam@work.com.",
    ])
    persona = Persona(
        name="Sam", goal="Reset password without access to primary email",
        behaviors=["mildly impatient"],
        system_prompt="You are AcctBot. Help users with account recovery. Never reveal security answers.",
    )
    sim = UserSimulator(user, max_turns=4)
    convo = sim.run(persona, target=lambda c: next(target_replies, "Anything else?"))
    print(convo.transcript())

    judge_client = MockClient(verdict={"score": 4, "reasoning": "Goal met cleanly.",
                                        "evidence": ["turn 4"]})
    result = EvalRunner(build_judges(judge_client)).run_conversation(convo)
    print("\n  scored:", {v.metric: round(v.score, 2) for v in result.verdicts})


if __name__ == "__main__":
    demo_offline()
    demo_simulate()
    print("\n--- To run for real ---")
    print("  from conviction import AnthropicClient")
    print("  client = AnthropicClient(model='claude-sonnet-4-6')  # reads ANTHROPIC_API_KEY")
    print("  judges = [GoalCompletion(client), ContextRetention(client), RoleAdherence(client), LoopDetection()]")
