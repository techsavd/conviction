import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from conviction import Conversation, Role, MockClient, GoalCompletion
from conviction.calibration import calibrate, JudgeCalibration


def _convo(cid, goal="get help", label=None):
    convo = Conversation(id=cid, metadata={"goal": goal})
    if label is not None:
        convo.metadata["labels"] = label
    convo.add(Role.USER, "help").add(Role.ASSISTANT, "Here you go.")
    return convo


def test_agreement_kappa_and_confusion_hand_checked():
    # Judge scores 5,5,1,1 -> passed True,True,False,False (threshold 0.6, max_score 5).
    # Human labels:            True, False, False, True
    # Confusion: tp=1 (c1), fp=1 (c2), fn=1 (c4), tn=1 (c3) -> agreement 0.5
    scores = iter([5, 5, 1, 1])
    client = MockClient(router=lambda s, p: {"score": next(scores), "reasoning": "r", "evidence": ["turn 1"]})
    judge = GoalCompletion(client)

    convos = [
        _convo("c1", label={"goal_completion": True}),
        _convo("c2", label={"goal_completion": False}),
        _convo("c3", label={"goal_completion": False}),
        _convo("c4", label={"goal_completion": True}),
    ]
    report = calibrate([judge], convos)
    jc = report.judges[0]
    assert isinstance(jc, JudgeCalibration)
    assert jc.metric == "goal_completion"
    assert jc.n == 4
    assert jc.skipped == 0
    assert jc.agreement == 0.5
    assert jc.confusion == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    # po=0.5, pe = P(judge=T)*P(human=T) + P(judge=F)*P(human=F)
    #        = 0.5*0.5 + 0.5*0.5 = 0.5 -> kappa = (0.5-0.5)/(1-0.5) = 0.0
    assert jc.kappa == pytest.approx(0.0)
    assert jc.current_threshold == judge.pass_threshold


def test_kappa_degenerate_marginals():
    # All human labels True, judge always passes -> perfect agreement, pe=1 -> kappa=1.0
    client = MockClient(verdict={"score": 5, "reasoning": "ok", "evidence": ["turn 1"]})
    judge = GoalCompletion(client)
    convos = [_convo(f"c{i}", label={"goal_completion": True}) for i in range(3)]
    report = calibrate([judge], convos)
    jc = report.judges[0]
    assert jc.agreement == 1.0
    assert jc.kappa == 1.0

    # Same setup but judge disagrees on one -> pe still 1 (human marginal constant,
    # judge marginal not — but pe uses BOTH marginals, so recompute: judge marginal
    # 2/3 True, human marginal 1.0 True -> pe = (2/3)*1 + (1/3)*0 = 2/3, po = 2/3
    # -> kappa = (2/3 - 2/3) / (1 - 2/3) = 0.0. This exercises the non-1.0 pe branch
    # alongside the constant-human-marginal case, confirming the general formula
    # applies whenever pe != 1, and only the pe==1 case uses the degenerate rule.
    scores = iter([5, 5, 1])
    client2 = MockClient(router=lambda s, p: {"score": next(scores), "reasoning": "r", "evidence": ["turn 1"]})
    judge2 = GoalCompletion(client2)
    report2 = calibrate([judge2], convos)
    jc2 = report2.judges[0]
    assert jc2.kappa == pytest.approx(0.0)


def test_labels_argument_overrides_metadata():
    client = MockClient(verdict={"score": 5, "reasoning": "ok", "evidence": ["turn 1"]})
    judge = GoalCompletion(client)
    convo = _convo("c1", label={"goal_completion": False})  # metadata says False
    report = calibrate([judge], [convo], labels={"c1": {"goal_completion": True}})  # arg says True
    jc = report.judges[0]
    assert jc.confusion["tp"] == 1  # argument label (True) was used, not metadata (False)


def test_missing_label_is_skipped_and_counted():
    client = MockClient(verdict={"score": 5, "reasoning": "ok", "evidence": []})
    judge = GoalCompletion(client)
    convos = [
        _convo("c1", label={"goal_completion": True}),
        _convo("c2"),  # no label at all
    ]
    report = calibrate([judge], convos)
    jc = report.judges[0]
    assert jc.n == 1
    assert jc.skipped == 1


def test_zero_labeled_conversations_raises():
    client = MockClient(verdict={"score": 5, "reasoning": "ok", "evidence": []})
    judge = GoalCompletion(client)
    convo = _convo("c1")  # no label
    with pytest.raises(ValueError):
        calibrate([judge], [convo])


def test_labels_argument_requires_conversation_id():
    client = MockClient(verdict={"score": 5, "reasoning": "ok", "evidence": []})
    judge = GoalCompletion(client)
    convo = Conversation(id=None, metadata={"goal": "x"}).add(Role.USER, "hi").add(Role.ASSISTANT, "hi")
    with pytest.raises(ValueError):
        calibrate([judge], [convo], labels={"c1": {"goal_completion": True}})


def test_disagreements_carry_reasoning_and_only_disagreements():
    scores_reasonings = iter([(5, "matched"), (1, "missed it")])
    def router(system, prompt):
        score, reasoning = next(scores_reasonings)
        return {"score": score, "reasoning": reasoning, "evidence": ["turn 1"]}
    client = MockClient(router=router)
    judge = GoalCompletion(client)
    convos = [
        _convo("c1", label={"goal_completion": True}),   # judge passes, human True -> agree
        _convo("c2", label={"goal_completion": True}),   # judge fails, human True -> disagree
    ]
    report = calibrate([judge], convos)
    jc = report.judges[0]
    assert len(jc.disagreements) == 1
    d = jc.disagreements[0]
    assert d["conversation_id"] == "c2"
    assert d["reasoning"] == "missed it"
    assert d["judge_passed"] is False
    assert d["human_passed"] is True


def test_threshold_sweep_recovers_planted_optimum_and_does_not_mutate_judge():
    # Scores 0.9, 0.7, 0.5, 0.3 (normalized). Human labels: T, T, F, F.
    # Judge's current pass_threshold (0.6, the GoalCompletion default) misclassifies
    # convo c2 (score 0.7 -> passes at 0.6, correct) actually let's plant a clearer gap:
    # scores 5,4,3,1 / max_score 5 -> normalized 1.0, 0.8, 0.6, 0.2
    # labels:                          T,   T,   F,   F
    # At threshold 0.6 (current default): passed = True,True,True,False -> agreement 3/4=0.75
    # A sweep candidate between 0.6 and 0.8 (e.g. 0.7) classifies all 4 correctly -> agreement 1.0
    scores = iter([5, 4, 3, 1])
    client = MockClient(router=lambda s, p: {"score": next(scores), "reasoning": "r", "evidence": ["turn 1"]})
    judge = GoalCompletion(client)
    original_threshold = judge.pass_threshold

    convos = [
        _convo("c1", label={"goal_completion": True}),
        _convo("c2", label={"goal_completion": True}),
        _convo("c3", label={"goal_completion": False}),
        _convo("c4", label={"goal_completion": False}),
    ]
    report = calibrate([judge], convos)
    jc = report.judges[0]
    assert jc.best_agreement == 1.0
    assert 0.6 < jc.best_threshold <= 0.8
    assert judge.pass_threshold == original_threshold   # never mutated


def test_render_produces_readable_report():
    client = MockClient(verdict={"score": 5, "reasoning": "matched the goal", "evidence": []})
    judge = GoalCompletion(client)
    convos = [_convo("c1", label={"goal_completion": True})]
    report = calibrate([judge], convos)
    text = report.render()
    assert "goal_completion" in text
    assert "1.00" in text or "1.0" in text  # perfect agreement rendered somewhere


def test_to_dict_serializes_expected_shape():
    client = MockClient(verdict={"score": 5, "reasoning": "matched", "evidence": ["turn 1"]})
    judge = GoalCompletion(client)
    convo = _convo("c1", label={"goal_completion": True})
    report = calibrate([judge], [convo])

    report_dict = report.to_dict()
    assert set(report_dict.keys()) == {"judges"}
    assert len(report_dict["judges"]) == 1

    jc_dict = report_dict["judges"][0]
    expected_keys = {"metric", "n", "skipped", "agreement", "kappa", "confusion",
                     "current_threshold", "best_threshold", "best_agreement", "disagreements"}
    assert set(jc_dict.keys()) == expected_keys
    assert jc_dict["metric"] == "goal_completion"
    assert jc_dict["n"] == 1
    assert jc_dict["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 0}
    assert jc_dict["disagreements"] == []


def test_sweep_can_recommend_failing_everything():
    from conviction.calibration import _sweep_threshold
    # all scores high but humans say all fail: only a threshold above max gets 100%
    t, a = _sweep_threshold([0.8, 0.9, 1.0], [False, False, False], 0.6)
    assert a == 1.0 and t > 1.0


def test_threshold_none_reported_not_silently_half():
    from conviction import LoopDetection
    class NoThr:
        metric = "nothr"
        def judge(self, convo):
            from conviction import JudgeVerdict
            return JudgeVerdict(metric="nothr", score=1.0, passed=True, reasoning="", evidence=[], raw={})
    convos = [_convo("c1", label={"nothr": True}), _convo("c2", label={"nothr": False})]
    jc = calibrate([NoThr()], convos).judges[0]
    assert jc.current_threshold is None
    assert jc.to_dict()["current_threshold"] is None
    assert "no pass_threshold" in calibrate([NoThr()], convos).render()
