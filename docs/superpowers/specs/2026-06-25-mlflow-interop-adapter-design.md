# MLflow Interop Adapter — Design

**Date:** 2026-06-25
**Status:** Approved (brainstorm) — pending implementation plan
**Component:** `conviction` ↔ MLflow GenAI evaluation interop

## Problem

MLflow's GenAI evaluation suite (3.x) has independently converged on conviction's
thesis: the conversation as the unit of evaluation, with built-in multi-turn judges
(`KnowledgeRetention`, `UserFrustration`, `ConversationCompleteness`,
`ConversationalRoleAdherence`, …), declarative `make_judge()` authoring, and
judge↔human alignment (`align()` via DSPy SIMBA). MLflow is a large, mature incumbent
with tracking UI, dashboards, and an `mlflow.genai.evaluate(data, predict_fn, scorers)`
loop.

conviction's durable, non-overlapping value is its **`UserSimulator`** (persona-driven
synthetic multi-turn generation against the real agent under test) and its
**bias-aware judge kernel** (rubric + evidence-required + reason-before-score +
calibrated threshold, plus the just-shipped structured-output / self-consistency /
pairwise / position-swap robustness package). MLflow even has an open feature request
to extend `make_judge` for multi-turn — that surface is still maturing.

The strategic framing chosen is **complement, not compete**: keep conviction's kernel
independent, and build a thin adapter so conviction's differentiators run *inside*
MLflow's evaluate loop and tracking. This spec covers that interop adapter. A separate
follow-up spec will cover bringing MLflow's **alignment** idea natively into conviction
(roadmap #3 — see Non-Goals).

## Goals

- Let MLflow users run conviction's conversation judges as MLflow scorers inside
  `mlflow.genai.evaluate(scorers=[...])`.
- Feed conviction's `UserSimulator` output into MLflow's evaluate loop as a dataset.
- Convert losslessly between a conviction `Conversation` and MLflow's messages/trace
  representation (the shared substrate; also serves conviction roadmap #1, trace
  ingestion).
- Log a conviction `Report` to an MLflow run (metrics + artifact).
- Ship all of this **without adding any dependency to conviction's core**.

## Non-Goals

- Native judge↔human alignment / calibration harness (SIMBA-style) — **explicit
  follow-up spec**, conviction roadmap #3.
- Reimplementing MLflow's built-in judges inside conviction.
- Wrapping `PairwiseJudge` as a per-row scorer — pairwise is comparison-shaped, not a
  per-row metric. Excluded by design (noted in Capability 2).
- A Databricks-managed-only path. The adapter targets open-source MLflow; anything
  Databricks-gated (e.g. the managed Safety judge) is out of scope.

## Hard Constraints (do not regress)

- **Stdlib-only core, BYO-key, local-first.** `conviction/` core must never import
  `mlflow`. All MLflow contact is confined to one submodule, lazily imported.
- **Zero-dep core test suite.** `python -m pytest` must pass with only the stdlib
  installed. MLflow-touching tests are guarded with `pytest.importorskip("mlflow")`
  and skip cleanly when MLflow is absent.
- **Backward compatibility.** No changes to existing public symbols or behavior. The
  adapter is purely additive and opt-in via a new import path.
- **The adapter never constructs model clients.** Judges still carry the user's own
  `LLMClient`; the adapter only wires existing objects together.

## Design

### Packaging & guardrail

- New package directory `conviction/integrations/` containing `mlflow.py`.
- `conviction/integrations/` and `conviction/integrations/mlflow.py` are **not**
  imported by `conviction/__init__.py`. A plain `pip install conviction` never pulls
  MLflow; users opt in with `from conviction.integrations.mlflow import ...`.
- New optional extra in `pyproject.toml`:
  `mlflow = ["mlflow>=3.7"]` (3.7 is where multi-turn/session judges landed). Also
  add `mlflow` to the `dev` extra so CI can exercise the guarded tests when present.
- `import mlflow` (and `from mlflow.entities import Feedback`, etc.) happens **lazily
  inside the MLflow-touching functions**, never at module top — mirroring the existing
  lazy `from anthropic import Anthropic` in `client.py`. This is load-bearing: the pure
  helpers (`conversation_to_messages`, `messages_to_conversation`,
  `verdict_to_feedback_fields`, `simulate_dataset`) live in the same module and must be
  importable and testable with only the stdlib installed. So
  `from conviction.integrations.mlflow import conversation_to_messages` must succeed
  when MLflow is absent; only *calling* an MLflow-touching function triggers the import.
- **Guard invariant:** a test imports `conviction` (the core) and asserts
  `"mlflow" not in sys.modules`.

### Capability 1 — Conversation ↔ messages/trace (foundation)

Pure, stdlib-only conversions (the substrate the other capabilities build on):

```python
def conversation_to_messages(convo: Conversation, include_system: bool = False) -> list[dict]:
    """[{"role": <role>, "content": <text>}, ...] in turn order."""

def messages_to_conversation(messages: list[dict], *, id: str | None = None,
                             metadata: dict | None = None) -> Conversation:
    """Inverse. Unknown roles map to Role via Role(<str>)."""
```

- Round-trip is lossless for role + content + order:
  `messages_to_conversation(conversation_to_messages(c))` preserves the non-system
  turns (system included only when `include_system=True`).
- Thin MLflow-touching wrappers (lazy; live in the same module):

```python
def conversation_to_trace(convo: Conversation):     # -> mlflow.entities.Trace
def trace_to_conversation(trace) -> Conversation:   # accepts an mlflow Trace
```

  These reuse the pure messages conversion and only add MLflow span/trace construction
  and extraction.

### Capability 2 — Judges → MLflow scorers

```python
def as_scorer(judge, name: str | None = None):
    """Wrap a conviction judge as an MLflow @scorer-decorated callable."""

def as_scorers(judges: list) -> list:
    """Convenience: [as_scorer(j) for j in judges]."""
```

- `judge` is anything exposing `.judge(convo) -> JudgeVerdict` (the concrete judges,
  `Ensemble`). The wrapper is an `@scorer`-decorated function with MLflow's
  keyword-only signature `(*, inputs, outputs, expectations, trace)`.
- Inside the wrapper: reconstruct a `Conversation` from `trace` when present (via
  `trace_to_conversation`), else from `inputs`/`outputs` messages; call
  `judge.judge(convo)`; map the `JudgeVerdict` to an MLflow `Feedback`:
  - `value` = `verdict.score` (normalized 0..1 float)
  - `rationale` = `verdict.reasoning` followed by the cited `evidence`
  - `name` = `name` arg or `verdict.metric`
  - `source` = an MLflow assessment source of type `LLM_JUDGE` (or `CODE` for the
    deterministic `LoopDetection`)
- The pure mapping `verdict_to_feedback_fields(verdict, name) -> dict` (value,
  rationale, name, source-kind) is factored out so it is testable without importing
  MLflow; only the final `Feedback(**fields)` construction and `@scorer` decoration
  need MLflow.
- `PairwiseJudge` is **not** wrapped (comparison-shaped, not per-row) — documented.

### Capability 3 — Simulator → MLflow dataset

```python
def simulate_dataset(simulator, personas: list, target,
                     opening: str | None = None) -> list[dict]:
    """Run UserSimulator per persona; return MLflow evaluate() `data` rows."""
```

- For each persona: `convo = simulator.run(persona, target=target, opening=opening)`,
  then build a row carrying the conversation as MLflow `inputs` (messages) and
  `expectations` derived from the persona (e.g. `{"goal": persona.goal}`), plus the
  persona name as a row id/tag.
- Pure orchestration over the *existing* `UserSimulator` and the Capability-1
  conversion — fully testable keyless with `MockClient` (no MLflow import needed to
  assert the row shape; an `importorskip` test confirms it is accepted by
  `mlflow.genai.evaluate`).

### Capability 4 — Report → MLflow run metrics

```python
def log_report(report, run_id: str | None = None) -> None:
    """Log pass_rate + per-metric means as MLflow metrics and report.to_dict()
    as a JSON artifact to the active or given run."""
```

- Logs `report.pass_rate` and each entry of `report.metric_means()` via
  `mlflow.log_metric`, and `report.to_dict()` via `mlflow.log_dict` (JSON artifact).
- Thin and MLflow-touching; the data it logs comes straight from the existing
  `Report` API.

## Public API (new)

From `conviction.integrations.mlflow`:

- `conversation_to_messages`, `messages_to_conversation`
- `conversation_to_trace`, `trace_to_conversation`
- `as_scorer`, `as_scorers`
- `simulate_dataset`
- `log_report`

No changes to `conviction/__init__.py` exports (keeping MLflow out of the core import
path is the whole point). The submodule is documented in the README under an
"MLflow interop (optional)" section.

## Testing (the agreed posture)

Split every capability into a **pure** part (stdlib, keyless) and a **thin MLflow
wrapper** (guarded). New file `tests/test_mlflow_adapter.py`.

**Pure tests — run always, no MLflow import:**
1. `conversation_to_messages` / `messages_to_conversation` round-trip preserves
   role + content + order; `include_system` behavior.
2. `verdict_to_feedback_fields` maps a `JudgeVerdict` to the right value / rationale
   (reasoning + evidence) / name / source-kind, including `LoopDetection` → `CODE`.
3. `simulate_dataset` over a `MockClient`-backed `UserSimulator` produces one row per
   persona with the expected `inputs` (messages) and `expectations` shape.
4. **Guard invariant:** importing `conviction` leaves `"mlflow" not in sys.modules`.

**Guarded tests — `pytest.importorskip("mlflow")`, skip when absent:**
5. `as_scorer(GoalCompletion(MockClient(...)))` returns an MLflow scorer that, given a
   trace/messages row, returns a `Feedback` with the mapped fields.
6. End-to-end smoke: a tiny `mlflow.genai.evaluate(data=simulate_dataset(...),
   predict_fn=..., scorers=as_scorers([...]))` run completes and yields per-metric
   results. Keyless (judges backed by `MockClient`).
7. `conversation_to_trace` / `trace_to_conversation` round-trip through a real MLflow
   `Trace`.
8. `log_report` writes the metrics + artifact to an MLflow run (local file store).

`python -m pytest` with only stdlib installed runs tests 1–4 and skips 5–8.

## Risks / open considerations

- **MLflow API drift.** The exact `Feedback` import path (`mlflow.entities.Feedback`),
  the `AssessmentSource`/source-kind enum, and the multi-turn `data` row schema are
  pinned against live MLflow docs at implementation time; the pure/guarded split
  contains the blast radius of any drift to the thin wrappers.
- **`Ensemble` cost inside evaluate.** Wrapping an `Ensemble` multiplies model calls
  per row; documented as a cost note, same as the robustness spec.
- **Version floor.** `mlflow>=3.7` for multi-turn/session features; if a consumer is
  on older MLflow, the guarded tests skip and the scorers still work for per-row use.

## Follow-up (separate spec, next cycle)

Native judge↔human **alignment / calibration harness** for conviction (roadmap #3):
measure judge↔human agreement on labeled examples and auto-tune rubric/threshold
(SIMBA-style), with no MLflow dependency. Brainstormed and specced on its own cycle.
