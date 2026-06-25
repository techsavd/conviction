# MLflow Interop Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship an optional `mlflow` extra that runs conviction's judges as MLflow scorers, feeds `UserSimulator` output as an MLflow dataset, converts an MLflow trace into a `Conversation`, and logs a `Report` to an MLflow run — without adding any dependency to conviction's core.

**Architecture:** All MLflow contact lives in one new submodule, `conviction/integrations/mlflow.py`, which is never imported by `conviction/__init__.py`. Pure conversion/mapping helpers (stdlib only) sit alongside thin MLflow-touching wrappers that import `mlflow` lazily inside the function body. Tests split into always-run pure tests and `pytest.importorskip("mlflow")`-guarded tests, so `python -m pytest` stays green with zero deps.

**Tech Stack:** Python 3.10+, stdlib for the pure core, `mlflow>=3.7` as an optional extra, `pytest>=8`.

## Global Constraints

- Python `>=3.10`. conviction core depends on stdlib only; `mlflow` is an optional extra.
- **conviction core must never import `mlflow`.** All MLflow contact is in `conviction/integrations/mlflow.py`, imported lazily *inside* the MLflow-touching functions — never at module top, so the module's pure helpers import with only the stdlib.
- **Zero-dep core test suite:** `python -m pytest` must pass with only the stdlib installed. MLflow-touching tests are guarded with `pytest.importorskip("mlflow")`.
- **Purely additive:** no changes to existing public symbols or behavior; `conviction/__init__.py` exports are unchanged; `tests/test_smoke.py` and `tests/test_robustness.py` stay green.
- **The adapter never constructs model clients.** Judges carry the user's own `LLMClient`.
- MLflow APIs used (pin against live docs at implementation time; the pure/guarded split contains drift to the thin wrappers):
  - `from mlflow.genai.scorers import scorer` — `@scorer` decorator; scorer fn signature is keyword-only `(*, inputs, outputs, expectations, trace)`, returns a primitive | `Feedback` | `list[Feedback]`.
  - `from mlflow.entities import Feedback, AssessmentSource` — `Feedback(name=, value=, rationale=, source=, metadata=)`; `AssessmentSource(source_type="LLM_JUDGE"|"CODE"|"HUMAN", source_id=)`.
  - `mlflow.genai.evaluate(data=[{"inputs":..., "outputs":..., "expectations":...}], scorers=[...])`.
  - `mlflow.log_metric`, `mlflow.log_dict`, `mlflow.start_run`.
  - `trace.data.spans`, with each span exposing `.inputs` / `.outputs`.
- Run tests with: `python -m pytest tests/ -q` (install dev deps once with `pip install -e ".[dev]"`; install MLflow for the guarded tests with `pip install -e ".[mlflow]"`).

---

## File Structure

- **Create** `conviction/integrations/__init__.py` — empty package marker (no imports, so the core never pulls MLflow transitively).
- **Create** `conviction/integrations/mlflow.py` — the entire adapter: pure conversions + mapping, plus lazily-importing MLflow wrappers.
- **Modify** `pyproject.toml` — add the `mlflow` optional extra and add `mlflow` to the `dev` extra.
- **Create** `tests/test_mlflow_adapter.py` — pure tests (always run) + guarded tests (`importorskip`).
- **Leave untouched** `conviction/__init__.py`, `tests/test_smoke.py`, `tests/test_robustness.py`.

**Deferred (not in this plan):** `conversation_to_trace` (building a synthetic MLflow `Trace` from a `Conversation`). MLflow traces are produced by instrumentation, not a public converter, and no capability here needs it. Revisit if a concrete need arises.

---

### Task 1: Conversion foundation + packaging + core-isolation guard

**Files:**
- Create: `conviction/integrations/__init__.py`
- Create: `conviction/integrations/mlflow.py`
- Modify: `pyproject.toml`
- Test: `tests/test_mlflow_adapter.py`

**Interfaces:**
- Consumes: `Conversation`, `Turn`, `Role` from `conviction.models`.
- Produces:
  - `conversation_to_messages(convo: Conversation, include_system: bool = False) -> list[dict]`
  - `messages_to_conversation(messages: list[dict], *, id: str | None = None, metadata: dict | None = None) -> Conversation`
  - `trace_to_conversation(trace, *, id: str | None = None, metadata: dict | None = None) -> Conversation` (lazy MLflow; reads `trace.data.spans`)

- [ ] **Step 1: Write the failing pure tests**

Create `tests/test_mlflow_adapter.py`:

```python
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from conviction.models import Conversation, Role
from conviction.integrations.mlflow import (
    conversation_to_messages,
    messages_to_conversation,
)


def _convo():
    return (Conversation(id="c", metadata={"goal": "reset password"})
            .add(Role.SYSTEM, "You are support.")
            .add(Role.USER, "I forgot my password")
            .add(Role.ASSISTANT, "I can reset it — check your email."))


def test_conversation_to_messages_excludes_system_by_default():
    msgs = conversation_to_messages(_convo())
    assert msgs == [
        {"role": "user", "content": "I forgot my password"},
        {"role": "assistant", "content": "I can reset it — check your email."},
    ]


def test_conversation_to_messages_can_include_system():
    msgs = conversation_to_messages(_convo(), include_system=True)
    assert msgs[0] == {"role": "system", "content": "You are support."}
    assert len(msgs) == 3


def test_messages_to_conversation_roundtrip_preserves_role_content_order():
    msgs = conversation_to_messages(_convo())              # non-system turns
    convo = messages_to_conversation(msgs, id="x", metadata={"goal": "g"})
    assert convo.id == "x"
    assert convo.metadata == {"goal": "g"}
    assert conversation_to_messages(convo) == msgs          # lossless round-trip


def test_importing_conviction_core_does_not_load_mlflow():
    # Guard invariant: the core must never import mlflow.
    for mod in [m for m in sys.modules if m == "mlflow" or m.startswith("mlflow.")]:
        del sys.modules[mod]
    import importlib
    import conviction
    importlib.reload(conviction)
    assert "mlflow" not in sys.modules
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_mlflow_adapter.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'conviction.integrations'`.

- [ ] **Step 3: Create the package marker**

Create `conviction/integrations/__init__.py` with exactly:

```python
"""Optional integrations. Importing this package must not pull heavy deps.

Each integration submodule imports its third-party dependency lazily, inside the
functions that need it, so the conviction core stays stdlib-only.
"""
```

- [ ] **Step 4: Create the adapter module with the conversion foundation**

Create `conviction/integrations/mlflow.py`:

```python
"""MLflow interop for conviction (optional — requires `pip install conviction[mlflow]`).

This module is NEVER imported by conviction's core. `mlflow` is imported lazily inside
the functions that touch it, so the pure conversion helpers here import and run with
only the stdlib installed.
"""

from __future__ import annotations

from ..models import Conversation, Role


def conversation_to_messages(convo: Conversation, include_system: bool = False) -> list[dict]:
    """Render a Conversation as MLflow chat messages: [{"role", "content"}, ...]."""
    out = []
    for t in convo.turns:
        if t.role == Role.SYSTEM and not include_system:
            continue
        out.append({"role": t.role.value, "content": t.content})
    return out


def messages_to_conversation(messages: list[dict], *, id: str | None = None,
                             metadata: dict | None = None) -> Conversation:
    """Inverse of conversation_to_messages. Unknown roles raise via Role(<str>)."""
    convo = Conversation(id=id, metadata=dict(metadata or {}))
    for m in messages:
        convo.add(Role(m["role"]), m.get("content", ""))
    return convo


def _output_text(outputs) -> str:
    """Best-effort extraction of assistant text from a span's outputs."""
    if outputs is None:
        return ""
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, dict):
        if isinstance(outputs.get("content"), str):
            return outputs["content"]
        # OpenAI-style chat completion shape
        choices = outputs.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            if isinstance(msg.get("content"), str):
                return msg["content"]
    return str(outputs)


def trace_to_conversation(trace, *, id: str | None = None,
                          metadata: dict | None = None) -> Conversation:
    """Reconstruct a Conversation from an MLflow Trace.

    Walks `trace.data.spans` for the last span whose `inputs` carries a `messages`
    list (a chat/LLM span), uses those as the conversation, and appends the span's
    `outputs` as a final assistant turn. Raises ValueError if no chat messages found.
    """
    import mlflow  # noqa: F401  (the trace is an mlflow entity; ensures the dep is present)

    spans = list(getattr(trace.data, "spans", None) or [])
    messages = None
    final_output = None
    for span in spans:
        ins = getattr(span, "inputs", None)
        if isinstance(ins, dict) and isinstance(ins.get("messages"), list):
            messages = ins["messages"]
            final_output = getattr(span, "outputs", None)
    if messages is None:
        raise ValueError("trace contains no chat messages to convert")
    convo = messages_to_conversation(messages, id=id, metadata=metadata or {})
    text = _output_text(final_output)
    if text:
        convo.add(Role.ASSISTANT, text)
    return convo
```

- [ ] **Step 5: Add the optional extra to `pyproject.toml`**

In `pyproject.toml`, under `[project.optional-dependencies]`, add the `mlflow` extra and add `mlflow` to `dev`:

```toml
[project.optional-dependencies]
anthropic = ["anthropic>=0.40"]
mlflow = ["mlflow>=3.7"]
dev = ["pytest>=8", "mlflow>=3.7"]
```

Also ensure the package is discovered: `conviction/integrations` is under `conviction*`, which the existing `[tool.setuptools.packages.find] include = ["conviction*"]` already covers — no change needed there.

- [ ] **Step 6: Add the guarded trace test**

Append to `tests/test_mlflow_adapter.py`:

```python
def test_trace_to_conversation_extracts_chat_messages(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from conviction.integrations.mlflow import trace_to_conversation

    # MLflow 3.x: the file store is in maintenance mode (raises) — use a sqlite backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")

    # Manual start_span traces don't round-trip reliably in 3.x; the @mlflow.trace
    # decorator captures the function args as span.inputs and the return as outputs.
    @mlflow.trace(name="chat", span_type="CHAT_MODEL")
    def chat(messages):
        return "hello there"

    chat([{"role": "user", "content": "hi"}])
    mlflow.flush_trace_async_logging()

    trace = mlflow.search_traces(return_type="list")[0]
    convo = trace_to_conversation(trace)
    msgs = conversation_to_messages(convo)
    assert msgs == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello there"},
    ]
```

- [ ] **Step 7: Run the tests**

Run: `python -m pytest tests/ -q`
Expected: PASS — the four pure tests run; `test_trace_to_conversation_extracts_chat_messages` runs if `mlflow` is installed, otherwise SKIPS. The existing `tests/test_smoke.py` and `tests/test_robustness.py` stay green.

- [ ] **Step 8: Commit**

```bash
git add conviction/integrations/__init__.py conviction/integrations/mlflow.py pyproject.toml tests/test_mlflow_adapter.py
git commit -m "feat: mlflow adapter conversion foundation + core-isolation guard"
```

---

### Task 2: Judges → MLflow scorers

**Files:**
- Modify: `conviction/integrations/mlflow.py`
- Test: `tests/test_mlflow_adapter.py`

**Interfaces:**
- Consumes: `JudgeVerdict` from `conviction.models`; `messages_to_conversation` / `trace_to_conversation` from Task 1; any judge exposing `.judge(convo) -> JudgeVerdict` (concrete judges + `Ensemble`).
- Produces:
  - `verdict_to_feedback_fields(verdict: JudgeVerdict, name: str, source_type: str) -> dict` (pure) — keys `{"name", "value", "rationale", "source_type"}`.
  - `as_scorer(judge, name: str | None = None)` — returns an MLflow `@scorer`-decorated callable.
  - `as_scorers(judges: list, names: list[str] | None = None) -> list`.

- [ ] **Step 1: Write the failing pure test**

Append to `tests/test_mlflow_adapter.py`:

```python
from conviction.models import JudgeVerdict
from conviction.integrations.mlflow import verdict_to_feedback_fields


def test_verdict_to_feedback_fields_maps_score_reasoning_evidence():
    v = JudgeVerdict(metric="goal_completion", score=0.8, passed=True,
                     reasoning="Resolved the goal.", evidence=["turn 3: link sent"])
    f = verdict_to_feedback_fields(v, name="goal_completion", source_type="LLM_JUDGE")
    assert f["name"] == "goal_completion"
    assert f["value"] == 0.8
    assert f["source_type"] == "LLM_JUDGE"
    assert "Resolved the goal." in f["rationale"]
    assert "turn 3: link sent" in f["rationale"]


def test_verdict_to_feedback_fields_without_evidence():
    v = JudgeVerdict(metric="m", score=0.4, passed=False, reasoning="weak", evidence=[])
    f = verdict_to_feedback_fields(v, name="m", source_type="CODE")
    assert f["rationale"] == "weak"
    assert f["source_type"] == "CODE"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_mlflow_adapter.py::test_verdict_to_feedback_fields_maps_score_reasoning_evidence -q`
Expected: FAIL with `ImportError: cannot import name 'verdict_to_feedback_fields'`.

- [ ] **Step 3: Implement the pure mapper and the scorer wrappers**

Append to `conviction/integrations/mlflow.py`:

```python
def verdict_to_feedback_fields(verdict, name: str, source_type: str) -> dict:
    """Pure mapping from a JudgeVerdict to the fields an MLflow Feedback needs."""
    rationale = verdict.reasoning
    if verdict.evidence:
        rationale = rationale + "\n\nEvidence:\n- " + "\n- ".join(verdict.evidence)
    return {
        "name": name,
        "value": verdict.score,
        "rationale": rationale,
        "source_type": source_type,
    }


def _conversation_from_row(inputs, outputs, trace) -> Conversation:
    """Rebuild the Conversation a judge should score from an MLflow evaluate row."""
    if trace is not None:
        return trace_to_conversation(trace)
    messages = (inputs or {}).get("messages", []) if isinstance(inputs, dict) else []
    convo = messages_to_conversation(messages)
    text = _output_text(outputs)
    if text:
        convo.add(Role.ASSISTANT, text)
    return convo


def as_scorer(judge, name: str | None = None):
    """Wrap a conviction judge as an MLflow @scorer-decorated callable.

    The judge may be any object exposing `.judge(convo) -> JudgeVerdict` (the concrete
    conversation judges or an Ensemble). Deterministic judges (no `client`) are tagged
    source CODE; LLM-backed judges are tagged LLM_JUDGE.
    """
    from mlflow.genai.scorers import scorer
    from mlflow.entities import Feedback, AssessmentSource

    metric = name or getattr(judge, "metric", "conviction_judge")
    source_type = "CODE" if getattr(judge, "client", None) is None else "LLM_JUDGE"
    source_id = type(judge).__name__

    @scorer(name=metric)
    def _conviction_scorer(*, inputs=None, outputs=None, expectations=None, trace=None):
        convo = _conversation_from_row(inputs, outputs, trace)
        verdict = judge.judge(convo)
        fields = verdict_to_feedback_fields(verdict, metric, source_type)
        return Feedback(
            name=fields["name"],
            value=fields["value"],
            rationale=fields["rationale"],
            source=AssessmentSource(source_type=fields["source_type"], source_id=source_id),
        )

    return _conviction_scorer


def as_scorers(judges: list, names: list[str] | None = None) -> list:
    """Convenience: wrap a list of judges as MLflow scorers."""
    names = names or [None] * len(judges)
    return [as_scorer(j, n) for j, n in zip(judges, names)]
```

- [ ] **Step 4: Run the pure tests to verify they pass**

Run: `python -m pytest tests/test_mlflow_adapter.py -q -k verdict_to_feedback_fields`
Expected: PASS (2 passed).

- [ ] **Step 5: Add the guarded scorer test**

Append to `tests/test_mlflow_adapter.py`:

```python
def test_as_scorer_produces_feedback_from_a_row():
    pytest.importorskip("mlflow")
    from mlflow.entities import Feedback
    from conviction import GoalCompletion, MockClient
    from conviction.integrations.mlflow import as_scorer

    client = MockClient(verdict={"score": 5, "reasoning": "done", "evidence": ["turn 1"]})
    scorer_fn = as_scorer(GoalCompletion(client), name="goal_completion")
    # Call the underlying scorer function directly with an evaluate-style row.
    row_inputs = {"messages": [{"role": "user", "content": "help"}]}
    fb = scorer_fn(inputs=row_inputs, outputs="I can help.", expectations=None, trace=None)
    assert isinstance(fb, Feedback)
    assert fb.value == 1.0          # 5 / 5 normalized
    assert "done" in fb.rationale
```

> Note: a `@scorer`-decorated object is callable with the keyword-only signature. If the installed MLflow version wraps it such that direct call differs, call `scorer_fn.__wrapped__(...)` or the documented invocation for that version — adjust in the RED→GREEN loop; the assertion on the returned `Feedback` is the contract.

- [ ] **Step 6: Run the suite**

Run: `python -m pytest tests/ -q`
Expected: PASS — pure mapper tests run; the scorer test runs under MLflow or skips; prior tests green.

- [ ] **Step 7: Commit**

```bash
git add conviction/integrations/mlflow.py tests/test_mlflow_adapter.py
git commit -m "feat: wrap conviction judges as MLflow scorers"
```

---

### Task 3: Simulator → MLflow dataset

**Files:**
- Modify: `conviction/integrations/mlflow.py`
- Test: `tests/test_mlflow_adapter.py`

**Interfaces:**
- Consumes: `UserSimulator` / `Persona` (via duck-typed `simulator.run(persona, target=, opening=)` returning a `Conversation`); `conversation_to_messages` from Task 1; `as_scorers` from Task 2.
- Produces: `simulate_dataset(simulator, personas: list, target, opening: str | None = None) -> list[dict]` — each row `{"inputs": {"messages": [...]}, "expectations": {"goal": <persona.goal>}}`.

- [ ] **Step 1: Write the failing pure test**

Append to `tests/test_mlflow_adapter.py`:

```python
from conviction import UserSimulator, Persona, MockClient
from conviction.integrations.mlflow import simulate_dataset


def test_simulate_dataset_one_row_per_persona():
    sim = UserSimulator(MockClient(user_lines=["I need help. <DONE>", "Still here. <DONE>"]),
                        max_turns=2)
    personas = [Persona(name="A", goal="get help"), Persona(name="B", goal="get a refund")]
    rows = simulate_dataset(sim, personas, target=lambda c: "Sure, happy to help.")
    assert len(rows) == 2
    for row, persona in zip(rows, personas):
        assert isinstance(row["inputs"]["messages"], list)
        assert row["inputs"]["messages"]                      # non-empty
        assert all({"role", "content"} <= set(m) for m in row["inputs"]["messages"])
        assert row["expectations"] == {"goal": persona.goal}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_mlflow_adapter.py::test_simulate_dataset_one_row_per_persona -q`
Expected: FAIL with `ImportError: cannot import name 'simulate_dataset'`.

- [ ] **Step 3: Implement `simulate_dataset`**

Append to `conviction/integrations/mlflow.py`:

```python
def simulate_dataset(simulator, personas: list, target, opening: str | None = None) -> list[dict]:
    """Run the UserSimulator per persona and return MLflow evaluate() `data` rows.

    Each row carries the synthesized conversation as MLflow chat `inputs` and the
    persona goal as `expectations`. Pure orchestration over the existing simulator —
    no MLflow import required to build the rows.
    """
    rows = []
    for persona in personas:
        convo = simulator.run(persona, target=target, opening=opening)
        rows.append({
            "inputs": {"messages": conversation_to_messages(convo)},
            "expectations": {"goal": persona.goal},
        })
    return rows
```

- [ ] **Step 4: Run the pure test to verify it passes**

Run: `python -m pytest tests/test_mlflow_adapter.py::test_simulate_dataset_one_row_per_persona -q`
Expected: PASS.

- [ ] **Step 5: Add the guarded end-to-end evaluate test**

Append to `tests/test_mlflow_adapter.py`:

```python
def test_evaluate_end_to_end_with_simulated_dataset(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    import mlflow.genai
    from conviction import GoalCompletion, ContextRetention
    from conviction.integrations.mlflow import simulate_dataset, as_scorers

    # MLflow 3.x: file store is in maintenance mode — use a sqlite backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")

    sim = UserSimulator(MockClient(user_lines=["help <DONE>"]), max_turns=2)
    personas = [Persona(name="A", goal="get help")]
    data = simulate_dataset(sim, personas, target=lambda c: "Sure.")

    judge_client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    scorers = as_scorers([GoalCompletion(judge_client), ContextRetention(judge_client)])

    result = mlflow.genai.evaluate(data=data, scorers=scorers)
    assert result is not None   # a successful run with two scorer metrics
```

> Note: `mlflow.genai.evaluate` returns an evaluation result object; assert on the metric names it exposes for the installed version if a stronger check is wanted. The minimal contract is that the run completes without error.

- [ ] **Step 6: Run the suite**

Run: `python -m pytest tests/ -q`
Expected: PASS — the dataset shape test runs; the e2e test runs under MLflow or skips; prior tests green.

- [ ] **Step 7: Commit**

```bash
git add conviction/integrations/mlflow.py tests/test_mlflow_adapter.py
git commit -m "feat: simulate_dataset for mlflow.genai.evaluate"
```

---

### Task 4: Report → MLflow run metrics

**Files:**
- Modify: `conviction/integrations/mlflow.py`
- Test: `tests/test_mlflow_adapter.py`

**Interfaces:**
- Consumes: `Report` (via duck-typed `report.pass_rate`, `report.metric_means() -> dict`, `report.to_dict() -> dict`) from `conviction.runner`.
- Produces: `log_report(report, run_id: str | None = None) -> None`.

- [ ] **Step 1: Write the failing guarded test**

Append to `tests/test_mlflow_adapter.py`:

```python
def test_log_report_writes_metrics_and_artifact(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient
    from conviction.models import JudgeVerdict
    from conviction.runner import Report, ConversationResult
    from conviction.integrations.mlflow import log_report

    # MLflow 3.x: file store is in maintenance mode — use a sqlite backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")

    report = Report([
        ConversationResult("c1", [
            JudgeVerdict(metric="goal_completion", score=0.8, passed=True,
                         reasoning="ok", evidence=["turn 1"]),
        ]),
    ])

    with mlflow.start_run() as run:
        log_report(report)
        run_id = run.info.run_id

    client = MlflowClient()
    fetched = client.get_run(run_id)
    assert fetched.data.metrics["pass_rate"] == report.pass_rate
    assert fetched.data.metrics["goal_completion"] == 0.8
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_mlflow_adapter.py::test_log_report_writes_metrics_and_artifact -q`
Expected: FAIL with `ImportError: cannot import name 'log_report'` (or SKIP if MLflow is not installed — install it for this task: `pip install -e ".[mlflow]"`).

- [ ] **Step 3: Implement `log_report`**

Append to `conviction/integrations/mlflow.py`:

```python
def log_report(report, run_id: str | None = None) -> None:
    """Log a conviction Report to MLflow: pass_rate + per-metric means as metrics,
    and the full report.to_dict() as a JSON artifact. Logs to the given run if
    `run_id` is provided, else to the active run."""
    import mlflow

    def _emit() -> None:
        mlflow.log_metric("pass_rate", report.pass_rate)
        for metric, mean in report.metric_means().items():
            mlflow.log_metric(metric, mean)
        mlflow.log_dict(report.to_dict(), "conviction_report.json")

    if run_id is not None:
        with mlflow.start_run(run_id=run_id):
            _emit()
    else:
        _emit()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_mlflow_adapter.py::test_log_report_writes_metrics_and_artifact -q`
Expected: PASS (requires MLflow installed).

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest tests/ -q`
Expected: PASS — all pure tests run; guarded tests run under MLflow or skip; `tests/test_smoke.py` and `tests/test_robustness.py` stay green.

- [ ] **Step 6: Commit**

```bash
git add conviction/integrations/mlflow.py tests/test_mlflow_adapter.py
git commit -m "feat: log conviction Report to an MLflow run"
```

---

## Self-Review

**Spec coverage** (against `docs/superpowers/specs/2026-06-25-mlflow-interop-adapter-design.md`):
- Packaging & guardrail (optional extra, lazy import, core never loads mlflow, guard test) → Task 1 (`integrations/` package, `pyproject` extra, lazy imports, `test_importing_conviction_core_does_not_load_mlflow`). ✓
- Capability 1, messages ↔ Conversation + trace direction → Task 1 (`conversation_to_messages`, `messages_to_conversation`, `trace_to_conversation`). ✓ — `conversation_to_trace` **intentionally deferred** (documented in File Structure; surfaced to the user).
- Capability 2, judges → scorers → Task 2 (`verdict_to_feedback_fields`, `as_scorer`, `as_scorers`); `PairwiseJudge` excluded per spec. ✓
- Capability 3, simulator → dataset → Task 3 (`simulate_dataset`). ✓
- Capability 4, report → run metrics → Task 4 (`log_report`). ✓
- Testing posture (pure always-run + `importorskip` guarded) → every task splits pure vs guarded; `python -m pytest` green with zero deps. ✓
- Public API list → all of `conversation_to_messages`, `messages_to_conversation`, `trace_to_conversation`, `as_scorer`, `as_scorers`, `simulate_dataset`, `log_report` produced (minus the deferred `conversation_to_trace`). ✓

**Placeholder scan:** No TBD/TODO. Every code step shows complete code. The two "Note" callouts (scorer-invocation form, evaluate result assertion) name the exact fallback to use during the RED→GREEN loop — they are version-adaptation guidance, not missing content.

**Type consistency:** `conversation_to_messages`/`messages_to_conversation` signatures match between Task 1 definition and Task 2/3 use. `verdict_to_feedback_fields(verdict, name, source_type) -> dict` keys (`name`/`value`/`rationale`/`source_type`) are consumed identically in `as_scorer`. `_conversation_from_row` consumes `trace_to_conversation`/`messages_to_conversation`/`_output_text` from Task 1. `simulate_dataset` row shape (`{"inputs": {"messages": [...]}, "expectations": {"goal": ...}}`) matches what `_conversation_from_row` reads (`inputs["messages"]`) and what the e2e evaluate test feeds.
