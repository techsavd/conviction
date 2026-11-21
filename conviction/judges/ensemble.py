"""Self-consistency: run a judge N times and aggregate, with a confidence signal.

A single LLM-judge sample is noisy. Sampling the same judge several times and
taking the median score blunts single-draw flukes; the spread across samples
becomes a confidence signal. Composes with anything exposing `.judge(convo)` —
including EvalRunner — because Ensemble exposes the same method.
"""

from __future__ import annotations

import statistics
from ..models import Conversation, JudgeVerdict


class Ensemble:
    def __init__(self, judge, samples: int = 3, pass_threshold: float | None = None):
        self.judge_impl = judge
        # Default to the wrapped judge's threshold so calibrate() sees the real
        # value; None (e.g. a judge with no threshold) means majority vote.
        if pass_threshold is None:
            pass_threshold = getattr(judge, "pass_threshold", None)
        self.pass_threshold = pass_threshold
        self.samples = max(1, samples)
        self.metric = getattr(judge, "metric", "ensemble")

    def judge(self, convo: Conversation) -> JudgeVerdict:
        verdicts = [self.judge_impl.judge(convo) for _ in range(self.samples)]
        scores = [v.score for v in verdicts]
        score = statistics.median(scores)
        if self.pass_threshold is not None:
            # median score >= threshold. For an even sample count the median is the
            # mean of the two middle scores, so e.g. 0.5/0.7 at 0.6 passes.
            passed = score >= self.pass_threshold
        else:
            # no threshold: strict majority of per-sample verdicts; an even split
            # (tie) resolves to False
            passed = sum(v.passed for v in verdicts) * 2 > len(verdicts)
        # Spread → confidence. pstdev of values in [0,1] is at most 0.5, so this
        # lands in [0.5, 1.0]; 1.0 means every sample agreed.
        confidence = 1.0 if len(scores) < 2 else max(0.0, min(1.0, 1.0 - statistics.pstdev(scores)))
        # Reasoning from the sample nearest the aggregate score.
        nearest = min(verdicts, key=lambda v: abs(v.score - score))
        evidence: list[str] = []
        for v in verdicts:
            for e in v.evidence:
                if e not in evidence:
                    evidence.append(e)
        return JudgeVerdict(
            metric=self.metric,
            score=score,
            passed=passed,
            reasoning=nearest.reasoning,
            evidence=evidence,
            raw={"confidence": confidence, "samples": [v.to_dict() for v in verdicts]},
        )
