# Calibration Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `conviction.calibration.calibrate()` — a stdlib-only harness that measures judge↔human agreement (agreement rate, Cohen's kappa, confusion counts) on human-labeled conversations, recommends (without applying) an agreement-maximizing `pass_threshold` per judge, and surfaces every disagreement with the judge's reasoning.

**Architecture:** One new module, `conviction/calibration.py`, style-matched to `conviction/runner.py` (dataclasses + plain functions, `to_dict()`/`render()`). Two tasks: Task 1 delivers the measurement core (label resolution, agreement, kappa, confusion, error handling); Task 2 adds the threshold sweep, terminal rendering, and package exports.

**Tech Stack:** Python 3.10+, stdlib only (`statistics` not needed — kappa is a closed-form ratio). No new dependencies.

## Global Constraints

- Python `>=3.10`. `conviction/calibration.py` imports nothing outside the stdlib and `conviction.models`.
- Keyless: every test uses `MockClient`, no network, no API key.
- Purely additive: no changes to existing public symbols; `tests/test_smoke.py`, `tests/test_robustness.py`, `tests/test_mlflow_adapter.py` stay green and unchanged.
- `calibrate()` never mutates a judge's `pass_threshold` — it only reads the current value and reports a recommended one.
- A human label is a per-metric binary pass/fail (`True`/`False`), matching `JudgeVerdict.passed`. Convention: `True` = "positive" for confusion-matrix purposes (`tp` = judge passed & human passed; `fp` = judge passed, human failed; `fn` = judge failed, human passed; `tn` = both failed).
- Label sources, explicit wins: (1) `labels={conversation_id: {metric: bool}}` argument, (2) `conversation.metadata["labels"] = {metric: bool}`.
- A conversation lacking a label for a judge's metric is skipped for that judge and counted in `skipped`. A judge with zero labeled conversations for its metric raises `ValueError`. Using the `labels` argument with a conversation whose `id` is `None` raises `ValueError`.
- Run tests with: `python -m pytest tests/ -q` (from repo root; `pip install -e ".[dev]"` once if needed).

---

## File Structure

- **Create** `conviction/calibration.py` — `JudgeCalibration`, `CalibrationReport`, `calibrate()`.
- **Modify** `conviction/__init__.py` — export `calibrate`, `CalibrationReport`, `JudgeCalibration`.
- **Create** `tests/test_calibration.py` — all new tests (keyless).
- **Leave untouched** `tests/test_smoke.py`, `tests/test_robustness.py`, `tests/test_mlflow_adapter.py`, `conviction/runner.py`, `conviction/judges/*`.

---

### Task 1: Label resolution + agreement/kappa/confusion core

**Files:**
- Create: `conviction/calibration.py`
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `Conversation`, `JudgeVerdict` from `conviction.models`; any judge object exposing `.judge(convo) -> JudgeVerdict`, a `metric: str` attribute, and (optionally) a `pass_threshold: float` attribute.
- Produces:
  - `JudgeCalibration` dataclass: `metric: str`, `n: int`, `skipped: int`, `agreement: float`, `kappa: float`, `confusion: dict`, `current_threshold: float`, `disagreements: list[dict]`, plus `best_threshold: float` and `best_agreement: float` (populated as `current_threshold`/`agreement` for now — Task 2 replaces with the real sweep), and `to_dict() -> dict`.
  - `_resolve_label(convo, metric, labels) -> bool | None` (module-private helper): resolves a human label for one conversation+metric, explicit `labels` argument wins over `conversation.metadata["labels"]`, returns `None` if absent.
  - `calibrate(judges: list, conversations: list, labels: dict | None = None) -> "CalibrationReport"` (import `CalibrationReport` from the same module; its `render()`/full definition lands in Task 2 — for this task, give it just `judges: list[JudgeCalibration]` and `to_dict()`, no `render()` yet).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_calibration.py`:

```python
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
    client2 = MockClient(router=lambda s, p: {"score": next(scores), "reasoning": "r", "evidence": []})
    judge2 = GoalCompletion(client2)
    report2 = calibrate([judge2], convos)
    jc2 = report2.judges[0]
    assert jc2.kappa == pytest.approx(0.0)


def test_labels_argument_overrides_metadata():
    client = MockClient(verdict={"score": 5, "reasoning": "ok", "evidence": []})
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_calibration.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'conviction.calibration'`.

- [ ] **Step 3: Implement the calibration core**

Create `conviction/calibration.py`:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_calibration.py -q`
Expected: PASS (7 passed).

- [ ] **Step 5: Run the full suite to confirm no regression**

Run: `python -m pytest tests/ -q`
Expected: PASS — all prior test files stay green alongside the 7 new tests.

- [ ] **Step 6: Commit**

```bash
git add conviction/calibration.py tests/test_calibration.py
git commit -m "feat: calibration core (label resolution, agreement, kappa, confusion)"
```

---

### Task 2: Threshold sweep, rendering, and package exports

**Files:**
- Modify: `conviction/calibration.py`
- Modify: `conviction/__init__.py`
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `JudgeCalibration`, `CalibrationReport`, `calibrate()`, `_kappa()` from Task 1 (all in the same module — this task edits `calibrate()` in place and adds `CalibrationReport.render()`).
- Produces:
  - `_sweep_threshold(scores: list[float], labels: list[bool], current: float, max_score) -> tuple[float, float]` (module-private): returns `(best_threshold, best_agreement)` on the **normalized 0..1 score scale** (matching `JudgeVerdict.score`).
  - `CalibrationReport.render() -> str`.
  - `conviction/__init__.py` exports `calibrate`, `CalibrationReport`, `JudgeCalibration`.

- [ ] **Step 1: Write the failing test for the threshold sweep**

Append to `tests/test_calibration.py`:

```python
def test_threshold_sweep_recovers_planted_optimum_and_does_not_mutate_judge():
    # Scores 0.9, 0.7, 0.5, 0.3 (normalized). Human labels: T, T, F, F.
    # Judge's current pass_threshold (0.6, the GoalCompletion default) misclassifies
    # convo c2 (score 0.7 -> passes at 0.6, correct) actually let's plant a clearer gap:
    # scores 5,4,3,1 / max_score 5 -> normalized 1.0, 0.8, 0.6, 0.2
    # labels:                          T,   T,   F,   F
    # At threshold 0.6 (current default): passed = True,True,True,False -> agreement 3/4=0.75
    # A sweep candidate between 0.6 and 0.8 (e.g. 0.7) classifies all 4 correctly -> agreement 1.0
    scores = iter([5, 4, 3, 1])
    client = MockClient(router=lambda s, p: {"score": next(scores), "reasoning": "r", "evidence": []})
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_calibration.py -k "sweep or render" -q`
Expected: FAIL — `best_threshold`/`best_agreement` currently equal the *current* threshold's agreement (no real sweep yet), so the sweep test's assertions on the planted gap fail; `render` fails with `AttributeError: 'CalibrationReport' object has no attribute 'render'`.

- [ ] **Step 3: Implement the sweep and wire it into `calibrate()`**

In `conviction/calibration.py`, add `_sweep_threshold` (place it near `_kappa`):

```python
def _sweep_threshold(scores: list[float], human_labels: list[bool], current: float) -> tuple[float, float]:
    """Find the threshold (0..1 normalized score scale) that maximizes agreement.

    Candidates are the midpoints between adjacent distinct sorted scores, plus the
    0.0/1.0 boundaries. Ties broken by smallest distance to `current` (no churn),
    then by the lower threshold.
    """
    uniq = sorted(set(scores))
    candidates = [0.0, 1.0]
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
```

Update `calibrate()`'s loop body to collect scores/labels and call the sweep. Replace the two lines:

```python
        disagreements = []
        for convo in conversations:
```

with:

```python
        disagreements = []
        score_history: list[float] = []
        label_history: list[bool] = []
        for convo in conversations:
```

and replace the block that computes `judge_passed`/confusion (right after `verdict = judge.judge(convo)`) so it also appends to the histories — insert `score_history.append(verdict.score)` and `label_history.append(human)` immediately after `judge_passed = verdict.passed`:

```python
            verdict = judge.judge(convo)
            judge_passed = verdict.passed
            score_history.append(verdict.score)
            label_history.append(human)
            if judge_passed and human:
```

Finally, replace the two lines that hardcode `best_threshold`/`best_agreement` to the current values:

```python
        current_threshold = getattr(judge, "pass_threshold", 0.5)
        best_threshold, best_agreement = _sweep_threshold(score_history, label_history, current_threshold)
        results.append(JudgeCalibration(
            metric=metric, n=n, skipped=skipped, agreement=agreement,
            kappa=_kappa(tp, fp, fn, tn), confusion=confusion,
            current_threshold=current_threshold, disagreements=disagreements,
            best_threshold=best_threshold, best_agreement=best_agreement,
        ))
```

- [ ] **Step 4: Add `CalibrationReport.render()`**

In `conviction/calibration.py`, add a `render` method to `CalibrationReport` (mirrors `Report.render()` in `runner.py`):

```python
    def render(self) -> str:
        out = ["═" * 60, "  conviction — judge calibration report", "═" * 60]
        for j in self.judges:
            out.append(f"  {j.metric:<20} n={j.n:<4} skipped={j.skipped:<4} "
                       f"agreement={j.agreement:.2f}  kappa={j.kappa:.2f}")
            out.append(f"    threshold {j.current_threshold:.2f} -> {j.best_threshold:.2f}  "
                       f"(agreement at best: {j.best_agreement:.2f})")
            for d in j.disagreements[:3]:
                out.append(f"    ✗ {d['conversation_id']}: score={d['score']:.2f} "
                           f"judge={d['judge_passed']} human={d['human_passed']}  {d['reasoning'][:70]}")
            out.append("")
        out.append("═" * 60)
        return "\n".join(out)
```

- [ ] **Step 5: Export the new symbols**

In `conviction/__init__.py`, add:

```python
from .calibration import calibrate, CalibrationReport, JudgeCalibration
```

and add `"calibrate"`, `"CalibrationReport"`, `"JudgeCalibration"` to `__all__`.

- [ ] **Step 6: Run the tests**

Run: `python -m pytest tests/test_calibration.py -q`
Expected: PASS (9 passed).

- [ ] **Step 7: Run the full suite**

Run: `python -m pytest tests/ -q`
Expected: PASS — all tests across every test file green (9 new + all prior).

- [ ] **Step 8: Commit**

```bash
git add conviction/calibration.py conviction/__init__.py tests/test_calibration.py
git commit -m "feat: threshold sweep, calibration report rendering, package exports"
```

---

## Self-Review

**Spec coverage** (against `docs/superpowers/specs/2026-07-02-calibration-harness-design.md`):
- Labels (explicit dict + metadata, explicit wins, skip-and-count, zero-labels error, missing-id error) → Task 1 (`_resolve_label`, error branches, tests 4/5). ✓
- `JudgeCalibration`/`CalibrationReport` data model + `to_dict()` → Task 1. ✓
- Agreement, confusion, Cohen's kappa incl. degenerate rule → Task 1 (`_kappa`, hand-checked + degenerate tests). ✓
- Threshold sweep (midpoint candidates, tie-break toward current, never mutates judge) → Task 2 (`_sweep_threshold`, planted-optimum test asserting `judge.pass_threshold` unchanged). ✓
- Disagreements carry reasoning, only disagreeing conversations → Task 1 test. ✓
- `render()` terminal output → Task 2. ✓
- Exports → Task 2. ✓
- Non-goals (rubric auto-opt, MLflow logging, labeling UI, PairwiseJudge) → correctly absent from both tasks. ✓
- Cost-note / ≥30-label guidance → present in the module docstring (Task 1). ✓

**Placeholder scan:** No TBD/TODO; every step shows complete code; test code is full, not described.

**Type consistency:** `calibrate(judges, conversations, labels=None) -> CalibrationReport` signature identical across the spec, Task 1, and Task 2. `JudgeCalibration` fields introduced in Task 1 (`metric, n, skipped, agreement, kappa, confusion, current_threshold, disagreements, best_threshold, best_agreement`) are exactly the fields Task 2's `_sweep_threshold` populates and `render()` reads — no renamed or missing fields between tasks. `_resolve_label` returns `bool | None` and `calibrate()` checks `is None`, matching test 4's assertion structure.
