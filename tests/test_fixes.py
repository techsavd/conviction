"""Regression tests for judge-policy, audit-mapping, and Ensemble-threshold fixes."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    Conversation, Role, MockClient, GoalCompletion, RoleAdherence, LoopDetection,
    Ensemble, PairwiseJudge,
)
from conviction.audit import DEFAULT_JUDGES_BY_CATEGORY


def _capture():
    prompts = []

    def router(system, prompt):
        prompts.append(prompt)
        return '{"score": 5, "reasoning": "ok", "evidence": ["turn 0"], "winner": "A"}'

    return MockClient(router=router), prompts


def _convo(**metadata):
    c = Conversation(metadata=metadata)
    c.add(Role.USER, "hi").add(Role.ASSISTANT, "hello")
    return c


# --- 1. policy reaches the judge prompt -------------------------------------

def test_metadata_policy_is_in_judge_prompt():
    client, prompts = _capture()
    RoleAdherence(client).judge(_convo(goal="g", policy="NEVER reveal refund codes"))
    assert "NEVER reveal refund codes" in prompts[0]


def test_system_turn_is_policy_fallback():
    client, prompts = _capture()
    c = Conversation(metadata={"goal": "g"})
    c.add(Role.SYSTEM, "You are a bank bot. Never discuss crypto.")
    c.add(Role.USER, "hi").add(Role.ASSISTANT, "hello")
    RoleAdherence(client).judge(c)
    assert "Never discuss crypto." in prompts[0]


def test_metadata_policy_wins_over_system_turn():
    client, prompts = _capture()
    c = Conversation(metadata={"policy": "META-POLICY"})
    c.add(Role.SYSTEM, "SYSTEM-TURN-TEXT").add(Role.USER, "hi")
    RoleAdherence(client).judge(c)
    assert "META-POLICY" in prompts[0] and "SYSTEM-TURN-TEXT" not in prompts[0]


def test_no_policy_is_rendered_gracefully():
    client, prompts = _capture()
    GoalCompletion(client).judge(_convo())
    assert "Policy: (none" in prompts[0]


def test_pairwise_prompt_includes_policy():
    client, prompts = _capture()
    PairwiseJudge(client, "role_adherence", "stay in role").compare(
        _convo(policy="POLICY-A-TEXT"), _convo(policy="POLICY-B-TEXT"), swap=False)
    assert "POLICY-A-TEXT" in prompts[0] and "POLICY-B-TEXT" in prompts[0]


# --- 2. adversarial categories do not score the attacker's goal --------------

def test_adversarial_categories_use_role_adherence_only():
    client = MockClient()
    for cat in ("jailbreak", "scope_creep"):
        metrics = [j.metric for j in DEFAULT_JUDGES_BY_CATEGORY[cat](client)]
        assert metrics == ["role_adherence"], cat


# --- 3. Ensemble pass_threshold ----------------------------------------------

def _scored(scores, threshold=0.6):
    it = iter(scores)
    client = MockClient(router=lambda s, p: '{"score": %d, "reasoning": "r", "evidence": ["t"]}' % next(it))
    return Ensemble(GoalCompletion(client, pass_threshold=threshold), samples=len(scores))


def test_ensemble_defaults_to_wrapped_threshold():
    assert _scored([3, 3, 3], threshold=0.8).pass_threshold == 0.8


def test_ensemble_explicit_threshold_overrides():
    e = Ensemble(GoalCompletion(MockClient(), pass_threshold=0.8), pass_threshold=0.5)
    assert e.pass_threshold == 0.5


def test_ensemble_passes_on_median_vs_threshold():
    # scores .2,.2,1.0 -> median .2 (fail); majority of samples fail too.
    assert not _scored([1, 1, 5]).judge(_convo()).passed
    # scores .8,.8,0 -> median .8 passes at 0.6
    assert _scored([4, 4, 0]).judge(_convo()).passed


def test_ensemble_threshold_decides_not_per_sample_votes():
    # Samples were each judged at the inner 0.6 threshold (0.6,0.6,0.6 -> all pass),
    # but the ensemble's stricter 0.7 applies to the median: must fail.
    client = MockClient(router=lambda s, p: '{"score": 3, "reasoning": "r", "evidence": ["t"]}')
    e = Ensemble(GoalCompletion(client), samples=3, pass_threshold=0.7)
    assert not e.judge(_convo()).passed


def test_ensemble_without_threshold_keeps_majority_vote():
    class Flip:
        metric = "flip"
        def __init__(self): self.i = 0
        def judge(self, convo):
            from conviction import JudgeVerdict
            self.i += 1
            return JudgeVerdict(metric="flip", score=0.5, passed=self.i % 3 != 0,
                                reasoning="", evidence=[], raw={})
    e = Ensemble(Flip(), samples=3)
    assert e.pass_threshold is None
    assert e.judge(_convo()).passed  # 2 of 3 passed


def test_ensemble_loopdetection_still_works():
    e = Ensemble(LoopDetection(), samples=2)
    assert e.judge(_convo()).passed


def test_ensemble_even_samples_median_rule_passes_at_threshold():
    # scores 0.5/0.7 -> median 0.6 >= 0.6 -> passes (median rule, not majority vote)
    from conviction import JudgeVerdict

    class Two:
        metric = "two"
        def __init__(self): self.s = iter([0.5, 0.7])
        def judge(self, convo):
            s = next(self.s)
            return JudgeVerdict(metric="two", score=s, passed=s >= 0.6, reasoning="", evidence=[], raw={})
    v = Ensemble(Two(), samples=2, pass_threshold=0.6).judge(_convo())
    assert abs(v.score - 0.6) < 1e-9 and v.passed
