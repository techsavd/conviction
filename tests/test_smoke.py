import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    Conversation, Role, MockClient, EvalRunner, UserSimulator, Persona,
    GoalCompletion, ContextRetention, LoopDetection,
)


def test_loop_detection_catches_repeats():
    convo = Conversation()
    convo.add(Role.USER, "help")
    convo.add(Role.ASSISTANT, "I can help you reset your password right now.")
    convo.add(Role.USER, "ok")
    convo.add(Role.ASSISTANT, "I can help you reset your password right now.")
    v = LoopDetection().judge(convo)
    assert not v.passed
    assert v.evidence, "should cite the duplicated turns"


def test_llm_judge_pipeline_runs_keyless():
    client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    convo = Conversation(id="t").add(Role.USER, "hi").add(Role.ASSISTANT, "hello, how can I help?")
    result = EvalRunner([GoalCompletion(client), ContextRetention(client)]).run_conversation(convo)
    assert len(result.verdicts) == 2
    assert all(0.0 <= v.score <= 1.0 for v in result.verdicts)


def test_simulator_produces_conversation():
    user = MockClient(user_lines=["I need help. <DONE>"])
    persona = Persona(name="X", goal="get help")
    convo = UserSimulator(user, max_turns=3).run(persona, target=lambda c: "Sure!")
    assert len(convo.user_turns) >= 1


if __name__ == "__main__":
    test_loop_detection_catches_repeats()
    test_llm_judge_pipeline_runs_keyless()
    test_simulator_produces_conversation()
    print("all smoke tests passed")
