"""Judge <-> human agreement measurement.

conviction's judges carry a pass_threshold documented as "tune against human
labels" — this module is the tuning. Given human-labeled conversations, calibrate()
measures how often each judge agrees with a human (agreement rate, Cohen's kappa,
confusion counts), and surfaces every disagreement with the judge's own reasoning
so a rubric can be fixed by hand. It never mutates a judge: apply a recommended
threshold via the judge's existing `pass_threshold=` constructor argument.

Cost note: calibrate() makes len(judges) * len(labeled conversations) judge calls.
Free and deterministic against MockClient; real-model runs cost accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from .models import Conversation


def _resolve_label(convo: Conversation, metric: str, labels: dict | None) -> bool | None:
    """Explicit `labels` argument wins over conversation.metadata['labels']."""
    if labels is not None:
        if convo.id is None:
            raise ValueError("conversation has no id; the `labels` argument requires one")
        per_convo = labels.get(convo.id)
        if per_convo is not None and metric in per_convo:
            return per_convo[metric]
    meta_labels = convo.metadata.get("labels") if convo.metadata else None
    if meta_labels and metric in meta_labels:
        return meta_labels[metric]
    return None


def _kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    p_judge_true = (tp + fp) / n
    p_human_true = (tp + fn) / n
    pe = p_judge_true * p_human_true + (1 - p_judge_true) * (1 - p_human_true)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


@dataclass
class JudgeCalibration:
    metric: str
    n: int
    skipped: int
    agreement: float
    kappa: float
    confusion: dict
    current_threshold: float
    disagreements: list[dict] = field(default_factory=list)
    best_threshold: float = 0.0
    best_agreement: float = 0.0

    def to_dict(self) -> dict:
        return {
            "metric": self.metric, "n": self.n, "skipped": self.skipped,
            "agreement": round(self.agreement, 3), "kappa": round(self.kappa, 3),
            "confusion": self.confusion,
            "current_threshold": self.current_threshold,
            "best_threshold": self.best_threshold,
            "best_agreement": round(self.best_agreement, 3),
            "disagreements": self.disagreements,
        }


@dataclass
class CalibrationReport:
    judges: list = field(default_factory=list)   # list[JudgeCalibration]

    def to_dict(self) -> dict:
        return {"judges": [j.to_dict() for j in self.judges]}


def calibrate(judges: list, conversations: list, labels: dict | None = None) -> CalibrationReport:
    results = []
    for judge in judges:
        metric = judge.metric
        n = 0
        skipped = 0
        tp = fp = fn = tn = 0
        disagreements = []
        for convo in conversations:
            human = _resolve_label(convo, metric, labels)
            if human is None:
                skipped += 1
                continue
            n += 1
            verdict = judge.judge(convo)
            judge_passed = verdict.passed
            if judge_passed and human:
                tp += 1
            elif judge_passed and not human:
                fp += 1
            elif not judge_passed and human:
                fn += 1
            else:
                tn += 1
            if judge_passed != human:
                disagreements.append({
                    "conversation_id": convo.id,
                    "score": verdict.score,
                    "judge_passed": judge_passed,
                    "human_passed": human,
                    "reasoning": verdict.reasoning,
                })
        if n == 0:
            raise ValueError(f"no labeled conversations for metric '{metric}'")
        agreement = (tp + tn) / n
        confusion = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        current_threshold = getattr(judge, "pass_threshold", 0.5)
        results.append(JudgeCalibration(
            metric=metric, n=n, skipped=skipped, agreement=agreement,
            kappa=_kappa(tp, fp, fn, tn), confusion=confusion,
            current_threshold=current_threshold, disagreements=disagreements,
            best_threshold=current_threshold, best_agreement=agreement,
        ))
    return CalibrationReport(results)
