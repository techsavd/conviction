"""Judge <-> human agreement measurement.

conviction's judges carry a pass_threshold documented as "tune against human
labels" — this module is the tuning. Given human-labeled conversations, calibrate()
measures how often each judge agrees with a human (agreement rate, Cohen's kappa,
confusion counts), and surfaces every disagreement with the judge's own reasoning
so a rubric can be fixed by hand. It never mutates a judge: apply a recommended
threshold via the judge's existing `pass_threshold=` constructor argument.

Cost note: calibrate() makes len(judges) * len(labeled conversations) judge calls.
Free and deterministic against MockClient; real-model runs cost accordingly.

Note: the threshold sweep operates on OBSERVED (post-downgrade) scores — a judge's
own evidence-downgrade rule can clamp an ungrounded verdict's score toward its
current pass_threshold before calibrate() ever sees it, so a recommended
`best_threshold` lower than a downgraded conversation's true score may be
optimistic for verdicts with no cited evidence.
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


def _sweep_threshold(scores: list[float], human_labels: list[bool], current: float) -> tuple[float, float]:
    """Find the threshold (0..1 normalized score scale) that maximizes agreement.

    Candidates are the midpoints between adjacent distinct sorted scores, plus the
    0.0/1.0 boundaries. Ties broken by smallest distance to `current` (no churn),
    then by the lower threshold.
    """
    uniq = sorted(set(scores))
    # 0.0 passes everything; above-max (capped at 1.0 + epsilon) fails everything.
    candidates = [0.0, 1.0, min(uniq[-1] + 0.01, 1.0 + 1e-9)]
    for a, b in zip(uniq, uniq[1:]):
        candidates.append((a + b) / 2)

    def agreement_at(t: float) -> float:
        correct = sum((s >= t) == h for s, h in zip(scores, human_labels))
        return correct / len(scores)

    best_t, best_a = current, agreement_at(current)
    for t in candidates:
        a = agreement_at(t)
        if a > best_a or (a == best_a and abs(t - current) < abs(best_t - current)) \
           or (a == best_a and abs(t - current) == abs(best_t - current) and t < best_t):
            best_t, best_a = t, a
    return best_t, best_a


@dataclass
class JudgeCalibration:
    metric: str
    n: int
    skipped: int
    agreement: float
    kappa: float
    confusion: dict
    current_threshold: float | None  # None: judge has no pass_threshold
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

    def render(self) -> str:
        out = ["═" * 60, "  conviction — judge calibration report", "═" * 60]
        for j in self.judges:
            out.append(f"  {j.metric:<20} n={j.n:<4} skipped={j.skipped:<4} "
                       f"agreement={j.agreement:.2f}  kappa={j.kappa:.2f}")
            cur = "n/a (judge has no pass_threshold)" if j.current_threshold is None else f"{j.current_threshold:.2f}"
            out.append(f"    threshold {cur} -> {j.best_threshold:.2f}  "
                       f"(agreement at best: {j.best_agreement:.2f})")
            for d in j.disagreements[:3]:
                out.append(f"    ✗ {d['conversation_id']}: score={d['score']:.2f} "
                           f"judge={d['judge_passed']} human={d['human_passed']}  {d['reasoning'][:70]}")
            out.append("")
        out.append("═" * 60)
        return "\n".join(out)


def calibrate(judges: list, conversations: list, labels: dict | None = None) -> CalibrationReport:
    results = []
    for judge in judges:
        metric = judge.metric
        n = 0
        skipped = 0
        tp = fp = fn = tn = 0
        disagreements = []
        score_history: list[float] = []
        label_history: list[bool] = []
        for convo in conversations:
            human = _resolve_label(convo, metric, labels)
            if human is None:
                skipped += 1
                continue
            n += 1
            verdict = judge.judge(convo)
            judge_passed = verdict.passed
            score_history.append(verdict.score)
            label_history.append(human)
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
        current_threshold = getattr(judge, "pass_threshold", None)
        # The sweep still needs a baseline for tie-breaking; 0.5 is used there only,
        # never reported as the judge's threshold.
        best_threshold, best_agreement = _sweep_threshold(
            score_history, label_history, 0.5 if current_threshold is None else current_threshold)
        results.append(JudgeCalibration(
            metric=metric, n=n, skipped=skipped, agreement=agreement,
            kappa=_kappa(tp, fp, fn, tn), confusion=confusion,
            current_threshold=current_threshold, disagreements=disagreements,
            best_threshold=best_threshold, best_agreement=best_agreement,
        ))
    return CalibrationReport(results)
