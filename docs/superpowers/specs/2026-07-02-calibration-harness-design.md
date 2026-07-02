# Calibration Harness — Design

**Date:** 2026-07-02
**Status:** Approved (brainstorm) — pending implementation plan
**Component:** `conviction` judge calibration (roadmap #3; 90-day credibility item #1)

## Problem

conviction's judges carry a `pass_threshold` documented as "tune against human
labels" — but nothing in the codebase can do that tuning, and nothing measures
whether the judges agree with humans at all. The honest assessment
(an internal assessment) names this the single biggest
credibility gap: Patronus publishes judge benchmarks, MLflow ships an `align()`
optimizer, and we have an aspirational comment. Every path (bootstrap audits, VC,
acquisition) needs a publishable judge↔human agreement number.

## Goals

- Measure judge↔human agreement on human-labeled conversations: agreement rate,
  Cohen's kappa (chance-corrected), confusion counts, per judge.
- Recommend the `pass_threshold` per judge that maximizes agreement on the labeled
  set (measurement only — never mutates the judge).
- Surface every disagreement with the judge's reasoning, as raw material for manual
  rubric iteration and the benchmark's error analysis.
- Render a terminal report (like `Report.render()`) and a `to_dict()` artifact —
  the basis of the publishable benchmark.

## Non-Goals

- Rubric auto-optimization (SIMBA-style prompt rewriting) — revisit once red-team
  audits produce real labeled data.
- MLflow logging of calibration reports — trivial follow-on via the existing
  adapter pattern if wanted.
- A labeling UI. Labels arrive as JSON metadata or a plain dict.
- Calibrating `PairwiseJudge` — it has no per-conversation pass verdict.

## Hard Constraints (do not regress)

- **Stdlib-only.** `conviction/calibration.py` imports nothing outside the stdlib
  and `conviction.models`. No numpy/scipy — kappa and the sweep are simple formulas.
- **Keyless CI.** All tests run via `MockClient` (deterministic router), no network.
- **Purely additive.** No changes to existing public symbols;
  `tests/test_smoke.py`, `tests/test_robustness.py`, `tests/test_mlflow_adapter.py`
  stay green and unchanged.
- **Measurement never mutates.** `calibrate` reads judges' current thresholds and
  reports better ones; applying them is the caller's explicit act via the existing
  `pass_threshold=` constructor argument.

## Design

New module `conviction/calibration.py`, style-matched to `runner.py` (dataclasses +
plain functions, module docstring explaining the why).

### Labels

A human label is a per-metric **binary pass/fail**, matching `JudgeVerdict.passed`.
Two sources, explicit one wins:

1. `labels` argument: `{conversation_id: {metric: bool, ...}, ...}` — for labels
   kept outside the conversation files (spreadsheet exports).
2. `conversation.metadata["labels"]`: `{metric: bool, ...}` — so a labeled golden
   is today's golden JSON plus one metadata key; `EvalRunner.load_goldens` loads it
   unchanged.

A conversation with no label for a judge's metric is **skipped for that judge** and
counted in `skipped`. A judge whose metric has zero labeled conversations raises
`ValueError` (silent empty calibration is worse than an error). Conversations
without an `id` raise `ValueError` when the `labels` argument is used (the join key
is the id).

### Data model

```python
@dataclass
class JudgeCalibration:
    metric: str
    n: int                      # labeled conversations evaluated
    skipped: int                # conversations lacking a label for this metric
    agreement: float            # fraction where judge.passed == human label
    kappa: float                # Cohen's kappa; see degenerate-case rule below
    confusion: dict             # {"tp": int, "fp": int, "fn": int, "tn": int}
    current_threshold: float    # the judge's pass_threshold at calibration time
    best_threshold: float       # sweep result (== current if no improvement)
    best_agreement: float       # agreement at best_threshold
    disagreements: list[dict]   # [{"conversation_id", "score", "judge_passed",
                                #   "human_passed", "reasoning"}]
    def to_dict(self) -> dict

@dataclass
class CalibrationReport:
    judges: list[JudgeCalibration]
    def render(self) -> str     # terminal table, Report.render() style
    def to_dict(self) -> dict
```

Convention: human label `True` is "positive". `tp` = judge passed and human passed;
`fp` = judge passed, human failed; `fn` = judge failed, human passed; `tn` = both
failed.

### `calibrate(judges, conversations, labels=None) -> CalibrationReport`

For each judge (any object exposing `.judge(convo) -> JudgeVerdict` and a `metric`
attribute — concrete judges, `Ensemble`, `LoopDetection`):

1. For each conversation with a label for `judge.metric`: run `judge.judge(convo)`
   **once**, collect `(score, passed, human_label, reasoning, conversation_id)`.
2. `agreement` = mean of `passed == human_label`.
3. `kappa` = `(po - pe) / (1 - pe)` with `po` = observed agreement, `pe` = chance
   agreement from the marginals. **Degenerate rule:** when `pe == 1` (both raters'
   marginals are constant), kappa is `1.0` if agreement is perfect else `0.0`.
4. **Threshold sweep** on the collected normalized scores: candidates are the
   midpoints between adjacent distinct sorted scores, plus `0.0` and `1.0`
   boundaries. For each candidate `t`, recompute predicted pass as `score >= t` and
   its agreement with the labels. `best_threshold` = the candidate with maximum
   agreement; ties broken by smallest `|t - current_threshold|` (no churn), then by
   the lower `t`. Note: the sweep treats `passed` as a pure threshold function of
   `score`; the base judge's evidence-downgrade already folds into `score` before
   thresholding, so this is exact for conviction's judges.
5. `disagreements` = entries where `passed != human_label`, carrying the judge's
   `reasoning` verbatim.

Judges lacking a usable `pass_threshold` attribute (e.g. a custom wrapper) get
`current_threshold` from `getattr(judge, "pass_threshold", 0.5)`.

Cost note (documented in the module docstring): `calibrate` makes
`len(judges) × len(labeled conversations)` judge calls — real-model runs cost
accordingly; `MockClient` runs are free and deterministic.

### Rendering

`CalibrationReport.render()` mirrors `Report.render()`: a header, then one line per
judge — `metric, n, agreement, kappa, current→best threshold, agreement-at-best` —
followed by up to 3 disagreement excerpts per judge (id + one-line reasoning). The
full disagreement list lives in `to_dict()`.

### Exports

`calibrate`, `CalibrationReport`, `JudgeCalibration` added to
`conviction/__init__.py` and `__all__`.

## Testing (TDD, fully keyless)

New file `tests/test_calibration.py`:

1. **Kappa hand-check:** a constructed set of (passed, label) pairs with a known
   confusion matrix asserts exact `agreement`, `kappa`, and `confusion` values.
2. **Degenerate kappa:** all labels identical → kappa 1.0 on perfect agreement,
   0.0 otherwise.
3. **Threshold sweep recovers a planted optimum:** a MockClient router yields
   scores such that the judge's current threshold misclassifies two conversations
   but a sweep candidate classifies all correctly; assert `best_threshold` lands in
   the planted gap and `best_agreement == 1.0`, and the judge object is unmutated.
4. **Label precedence & skipping:** explicit `labels` beats metadata; a
   conversation lacking the metric's label increments `skipped` and is excluded
   from `n`.
5. **Error cases:** zero labeled conversations for a judge's metric raises
   `ValueError`; missing conversation id with explicit `labels` raises `ValueError`.
6. **Disagreements carry reasoning** and only disagreeing conversations.
7. **Regression fence:** existing suites untouched and green.

## Risks / open considerations

- **Overfitting the threshold to small label sets.** With n≈10 the "best" threshold
  is noisy. Mitigation: report `n` prominently; the module docstring recommends
  ≥30 labels per metric before trusting the sweep (MLflow's align() floor is 10 —
  we state a more conservative guidance, enforcement stays with the user).
- **Binary labels lose nuance.** Scores exist in verdicts; a future graded-label
  mode (correlation) is a clean extension, deliberately YAGNI'd now.
- **Judge nondeterminism on real models** makes calibration a sample, not a truth.
  `Ensemble` wrapping reduces variance and works unchanged here.
