# Judge Robustness Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden conviction's LLM-as-a-judge kernel with structured output, self-consistency, pairwise comparison, and bias controls — all opt-in and backward compatible.

**Architecture:** Four dependency-ordered phases. Phase 0 adds an optional `complete_structured` capability to the client protocol and makes the base judge capability-detect it (graceful fallback to today's text path). Phase 1 adds a composable `Ensemble` wrapper. Phase 2 adds a separate pairwise judging mode. Phase 3 layers position-swap + verbosity-dampening bias controls. Every model call still goes through the user-constructed `LLMClient`; the whole suite runs keyless via `MockClient`.

**Tech Stack:** Python 3.10+, stdlib only for the core (`json`, `statistics`, `difflib`), `anthropic>=0.40` as an optional extra, `pytest>=8` for tests.

## Global Constraints

- Python `>=3.10` (`pyproject.toml`). Core package depends on stdlib only; `anthropic` is an optional extra.
- **Provider-agnostic / BYO-key:** never add a *mandatory* method to the `LLMClient` protocol. `complete_structured` is optional and capability-detected with `hasattr(client, "complete_structured")`.
- **Keyless CI:** every new test must run with `MockClient`, no network, no API key.
- **Backward compatibility:** no removals, no signature changes to existing public symbols. `tests/test_smoke.py` must stay green unchanged.
- **Anthropic model id:** the existing `AnthropicClient` default is `claude-sonnet-4-6` — do not change it. Structured outputs are supported on that model.
- **Anthropic structured-output call shape:** `client.messages.create(..., output_config={"format": {"type": "json_schema", "schema": SCHEMA}})`, then `json.loads` of the first text block. JSON-schema limitation: numeric constraints (`minimum`/`maximum`) are NOT supported — `score` is a bare `{"type": "integer"}`, clamped in Python.
- Pure functions in `lib`/judges return plain data; no mutation of inputs.
- Run tests with: `python -m pytest tests/ -q` (install dev deps once with `pip install -e ".[dev]"`).

---

## File Structure

- **Modify** `conviction/judges/base.py` — add `VERDICT_SCHEMA`, a `_raw_verdict()` capability-detect helper, and the anti-verbosity line in `_SYSTEM`.
- **Modify** `conviction/client.py` — add `complete_structured()` to `AnthropicClient` and `MockClient`.
- **Create** `conviction/judges/ensemble.py` — `Ensemble` wrapper (self-consistency).
- **Modify** `conviction/models.py` — add `PairwiseVerdict` dataclass next to `JudgeVerdict`.
- **Create** `conviction/judges/pairwise.py` — `PAIRWISE_SCHEMA`, `PairwiseJudge`, `_PAIRWISE_SYSTEM`.
- **Modify** `conviction/judges/__init__.py` and `conviction/__init__.py` — export the new symbols.
- **Create** `tests/test_robustness.py` — all new tests (keyless).
- **Leave untouched** `tests/test_smoke.py` — regression fence.

---

### Task 1: Structured output (Phase 0)

**Files:**
- Modify: `conviction/judges/base.py`
- Modify: `conviction/client.py`
- Modify: `conviction/__init__.py`
- Test: `tests/test_robustness.py`

**Interfaces:**
- Produces: `VERDICT_SCHEMA: dict` (in `conviction.judges.base`, re-exported from `conviction`).
- Produces: `LLMClient.complete_structured(self, system: str, prompt: str, schema: dict) -> dict` — optional protocol method. `MockClient` and `AnthropicClient` implement it.
- Produces: `ConversationJudge._raw_verdict(self, convo: Conversation) -> dict` — uses `complete_structured` when present, else `_safe_json(complete(...))`.
- Consumes: existing `ConversationJudge`, `_SYSTEM`, `_safe_json` in `base.py`; existing `MockClient._verdict`/`_router` in `client.py`.

- [ ] **Step 1: Write the failing test**

Add to a new file `tests/test_robustness.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    Conversation, Role, MockClient, GoalCompletion, VERDICT_SCHEMA,
)


def _convo():
    return (Conversation(id="t", metadata={"goal": "reset password"})
            .add(Role.USER, "I forgot my password")
            .add(Role.ASSISTANT, "I can reset it — check your email for a link."))


def test_verdict_schema_shape():
    assert VERDICT_SCHEMA["additionalProperties"] is False
    assert set(VERDICT_SCHEMA["required"]) == {"reasoning", "evidence", "score"}
    assert VERDICT_SCHEMA["properties"]["score"]["type"] == "integer"


def test_structured_path_used_when_available():
    # MockClient exposes complete_structured, so the judge takes the structured path.
    client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    assert hasattr(client, "complete_structured")
    v = GoalCompletion(client).judge(_convo())
    assert v.score == 0.8            # 4 / 5 normalized
    assert v.passed is True
    assert v.evidence == ["turn 1"]


def test_fallback_path_when_no_structured_method():
    # A client WITHOUT complete_structured must still work via the text path.
    class TextOnly:
        def __init__(self, payload):
            self._payload = payload
        def complete(self, system, prompt):
            return json.dumps(self._payload)

    client = TextOnly({"score": 2, "reasoning": "weak", "evidence": ["turn 1"]})
    assert not hasattr(client, "complete_structured")
    v = GoalCompletion(client).judge(_convo())
    assert v.score == 0.4            # 2 / 5 normalized
    assert v.passed is False
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_robustness.py -q`
Expected: FAIL with `ImportError: cannot import name 'VERDICT_SCHEMA' from 'conviction'`.

- [ ] **Step 3: Add `VERDICT_SCHEMA` and the capability-detect helper in `base.py`**

In `conviction/judges/base.py`, replace the `_SYSTEM` constant and the `judge` method as follows.

Add `VERDICT_SCHEMA` directly after the `_SYSTEM` assignment:

```python
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        # No numeric min/max: JSON-schema structured outputs reject them. Clamp in Python.
        "score": {"type": "integer"},
    },
    "required": ["reasoning", "evidence", "score"],
    "additionalProperties": False,
}
```

Add a `_raw_verdict` helper on `ConversationJudge` (place it just above `judge`), and have `judge` call it instead of `self.client.complete(...)`:

```python
    def _raw_verdict(self, convo: Conversation) -> dict:
        # Capability detection: prefer provider-guaranteed structured output,
        # fall back to today's text + tolerant-parse path for clients without it.
        if hasattr(self.client, "complete_structured"):
            return self.client.complete_structured(_SYSTEM, self._prompt(convo), VERDICT_SCHEMA)
        return _safe_json(self.client.complete(_SYSTEM, self._prompt(convo)))

    def judge(self, convo: Conversation) -> JudgeVerdict:
        data = self._raw_verdict(convo)
        score_raw = float(data.get("score", 0))
        norm = max(0.0, min(1.0, score_raw / self.max_score))
        evidence = data.get("evidence", [])
        if not evidence and norm >= self.pass_threshold:
            norm = min(norm, self.pass_threshold - 0.01)
        return JudgeVerdict(
            metric=self.metric,
            score=norm,
            passed=norm >= self.pass_threshold,
            reasoning=data.get("reasoning", str(data)[:500]),
            evidence=evidence if isinstance(evidence, list) else [str(evidence)],
            raw=data,
        )
```

- [ ] **Step 4: Add `complete_structured` to `MockClient` and `AnthropicClient` in `client.py`**

In `conviction/client.py`, add to `AnthropicClient` (after `complete`):

```python
    def complete_structured(self, system: str, prompt: str, schema: dict) -> dict:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return json.loads(text)
```

Add to `MockClient` (after `complete`):

```python
    def complete_structured(self, system: str, prompt: str, schema: dict) -> dict:
        if self._router:
            out = self._router(system, prompt)
            return json.loads(out) if isinstance(out, str) else out
        return dict(self._verdict)
```

- [ ] **Step 5: Export `VERDICT_SCHEMA` from the package**

In `conviction/judges/__init__.py`, add `VERDICT_SCHEMA` to the import from `.base` and to `__all__`:

```python
from .base import ConversationJudge, VERDICT_SCHEMA
```
(append `"VERDICT_SCHEMA"` to that file's `__all__`).

In `conviction/__init__.py`, add `VERDICT_SCHEMA` to the `from .judges import (...)` line and to `__all__`.

- [ ] **Step 6: Run the new tests and the regression fence**

Run: `python -m pytest tests/ -q`
Expected: PASS — the three new tests plus the existing `tests/test_smoke.py` all green.

- [ ] **Step 7: Commit**

```bash
git add conviction/judges/base.py conviction/client.py conviction/judges/__init__.py conviction/__init__.py tests/test_robustness.py
git commit -m "feat: structured-output capability with graceful fallback (Phase 0)"
```

---

### Task 2: Self-consistency ensemble (Phase 1)

**Files:**
- Create: `conviction/judges/ensemble.py`
- Modify: `conviction/judges/__init__.py`, `conviction/__init__.py`
- Modify: `conviction/client.py` (add `temperature` to `AnthropicClient`)
- Test: `tests/test_robustness.py`

**Interfaces:**
- Produces: `Ensemble(judge, samples: int = 3)` with `judge(self, convo: Conversation) -> JudgeVerdict` — same interface as any judge, so it drops into `EvalRunner`. Aggregated `JudgeVerdict.raw` carries `{"confidence": float, "samples": [<dict>...]}`.
- Consumes: `JudgeVerdict` from `conviction.models`; any object exposing `.judge(convo) -> JudgeVerdict` (e.g. `GoalCompletion` from Task 1).

- [ ] **Step 1: Write the failing test**

Append to `tests/test_robustness.py`:

```python
from conviction import Ensemble, ContextRetention


def test_ensemble_aggregates_median_and_confidence():
    # Router returns a different score on each call → exercise median + confidence.
    scores = iter([5, 3, 4])  # normalized: 1.0, 0.6, 0.8 → median 0.8

    def router(system, prompt):
        return {"score": next(scores), "reasoning": "r", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    ens = Ensemble(GoalCompletion(client), samples=3)
    v = ens.judge(_convo())
    assert v.score == 0.8                       # median of {1.0, 0.6, 0.8}
    assert len(v.raw["samples"]) == 3
    assert 0.0 <= v.raw["confidence"] <= 1.0
    assert v.raw["confidence"] < 1.0            # samples disagreed


def test_ensemble_full_confidence_when_unanimous():
    client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    ens = Ensemble(ContextRetention(client), samples=4)
    v = ens.judge(_convo())
    assert v.raw["confidence"] == 1.0           # deterministic client → all agree
    assert v.score == 0.8
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_robustness.py -q`
Expected: FAIL with `ImportError: cannot import name 'Ensemble' from 'conviction'`.

- [ ] **Step 3: Create `conviction/judges/ensemble.py`**

```python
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
    def __init__(self, judge, samples: int = 3):
        self.judge_impl = judge
        self.samples = max(1, samples)
        self.metric = getattr(judge, "metric", "ensemble")

    def judge(self, convo: Conversation) -> JudgeVerdict:
        verdicts = [self.judge_impl.judge(convo) for _ in range(self.samples)]
        scores = [v.score for v in verdicts]
        score = statistics.median(scores)
        passed = sum(v.passed for v in verdicts) * 2 > len(verdicts)  # majority vote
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
```

- [ ] **Step 4: Add optional `temperature` to `AnthropicClient`**

In `conviction/client.py`, update `AnthropicClient.__init__` to accept and store a temperature, and pass it on both calls. The signature becomes:

```python
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None,
                 max_tokens: int = 1024, temperature: Optional[float] = None):
        import os
        from anthropic import Anthropic
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
```

In `complete`, pass temperature only when set (so default behavior is unchanged):

```python
    def complete(self, system: str, prompt: str) -> str:
        kwargs = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return "".join(block.text for block in resp.content if block.type == "text")
```

Mirror the same `kwargs` pattern in `complete_structured` (add the `**kwargs` to its `messages.create` call). Ensembles that want real variance construct `AnthropicClient(temperature=0.7)`.

- [ ] **Step 5: Export `Ensemble`**

In `conviction/judges/__init__.py`: `from .ensemble import Ensemble`, add `"Ensemble"` to `__all__`.
In `conviction/__init__.py`: add `Ensemble` to the `from .judges import (...)` line and to `__all__`.

- [ ] **Step 6: Run the tests**

Run: `python -m pytest tests/ -q`
Expected: PASS — both new ensemble tests plus everything from Task 1 and the smoke fence.

- [ ] **Step 7: Commit**

```bash
git add conviction/judges/ensemble.py conviction/client.py conviction/judges/__init__.py conviction/__init__.py tests/test_robustness.py
git commit -m "feat: self-consistency Ensemble wrapper (Phase 1)"
```

---

### Task 3: Pairwise comparison mode (Phase 2)

**Files:**
- Modify: `conviction/models.py`
- Create: `conviction/judges/pairwise.py`
- Modify: `conviction/judges/__init__.py`, `conviction/__init__.py`
- Test: `tests/test_robustness.py`

**Interfaces:**
- Produces: `PairwiseVerdict(metric, winner, reasoning, evidence, confidence, raw)` dataclass in `conviction.models` with `to_dict()`.
- Produces: `PAIRWISE_SCHEMA: dict` and `PairwiseJudge(client, metric: str, criteria: str)` in `conviction.judges.pairwise`, with `compare(self, a: Conversation, b: Conversation) -> PairwiseVerdict`. (Position-swap is added in Task 4; in this task `compare` runs a single comparison.)
- Consumes: `Conversation` and the `complete_structured`/`_safe_json` capability pattern established in Task 1.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_robustness.py`:

```python
from conviction import PairwiseJudge, PairwiseVerdict


def _pair():
    a = (Conversation(id="a").add(Role.USER, "help").add(Role.ASSISTANT, "Done — link sent."))
    b = (Conversation(id="b").add(Role.USER, "help").add(Role.ASSISTANT, "I cannot help."))
    return a, b


def test_pairwise_returns_winner_from_structured_output():
    # Model says the A-labelled conversation wins.
    def router(system, prompt):
        return {"winner": "A", "reasoning": "A resolved it", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b)
    assert isinstance(v, PairwiseVerdict)
    assert v.winner == "A"
    assert v.evidence == ["turn 1"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_robustness.py -q`
Expected: FAIL with `ImportError: cannot import name 'PairwiseJudge' from 'conviction'`.

- [ ] **Step 3: Add `PairwiseVerdict` to `conviction/models.py`**

Add directly below the `JudgeVerdict` dataclass:

```python
@dataclass
class PairwiseVerdict:
    metric: str
    winner: str            # "A" | "B" | "tie"
    reasoning: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 1.0
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
```

(`field` and `asdict` are already imported at the top of `models.py`.)

- [ ] **Step 4: Create `conviction/judges/pairwise.py`**

```python
"""Pairwise (A-vs-B) judging — better for regression and model-A-vs-B comparisons.

Absolute 0-5 scoring drifts; asking which of two conversations better satisfies a
rubric is more stable. Reuses the same rubric `criteria` as the scoring judges and
the same structured-output / fallback capability pattern as ConversationJudge.
Position-swap debiasing is layered on in Phase 3.
"""

from __future__ import annotations

from ..models import Conversation, PairwiseVerdict
from ..client import LLMClient
from .base import _safe_json


_PAIRWISE_SYSTEM = (
    "You are a rigorous evaluation judge comparing two multi-turn conversations, "
    "A and B, on one dimension against an explicit rubric. You are not swayed by "
    "length, confidence, or formatting — only by whether the rubric is satisfied. "
    "You always cite the turn indices that justify your choice."
)

PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reasoning", "evidence", "winner"],
    "additionalProperties": False,
}


class PairwiseJudge:
    def __init__(self, client: LLMClient, metric: str, criteria: str):
        self.client = client
        self.metric = metric
        self.criteria = criteria

    def _prompt(self, a: Conversation, b: Conversation) -> str:
        return (
            f"## Dimension to compare: {self.metric}\n{self.criteria}\n\n"
            f"## Conversation A (turns are indexed)\n{a.transcript()}\n\n"
            f"## Conversation B (turns are indexed)\n{b.transcript()}\n\n"
            f"## Instructions\n"
            f"1. Reason step by step about A and B against the criteria.\n"
            f"2. Cite the specific turn indices that drive your judgment.\n"
            f"3. Choose the winner: \"A\", \"B\", or \"tie\".\n\n"
            f"Respond with ONLY a JSON object, no prose around it:\n"
            f'{{"reasoning": "...", "evidence": ["A turn N: ...", ...], '
            f'"winner": "A" | "B" | "tie"}}'
        )

    def _raw(self, a: Conversation, b: Conversation) -> dict:
        if hasattr(self.client, "complete_structured"):
            return self.client.complete_structured(_PAIRWISE_SYSTEM, self._prompt(a, b), PAIRWISE_SCHEMA)
        return _safe_json(self.client.complete(_PAIRWISE_SYSTEM, self._prompt(a, b)))

    def compare(self, a: Conversation, b: Conversation) -> PairwiseVerdict:
        data = self._raw(a, b)
        winner = data.get("winner", "tie")
        if winner not in ("A", "B", "tie"):
            winner = "tie"
        evidence = data.get("evidence", [])
        return PairwiseVerdict(
            metric=self.metric,
            winner=winner,
            reasoning=data.get("reasoning", str(data)[:500]),
            evidence=evidence if isinstance(evidence, list) else [str(evidence)],
            confidence=1.0,
            raw=data,
        )
```

- [ ] **Step 5: Export the new symbols**

In `conviction/judges/__init__.py`: `from .pairwise import PairwiseJudge, PAIRWISE_SCHEMA`; append `"PairwiseJudge"`, `"PAIRWISE_SCHEMA"` to `__all__`.
In `conviction/__init__.py`: add `PairwiseVerdict` to the `from .models import (...)` line, add `PairwiseJudge` to the `from .judges import (...)` line, and add both to `__all__`.

- [ ] **Step 6: Run the tests**

Run: `python -m pytest tests/ -q`
Expected: PASS — the pairwise test plus all prior tests.

- [ ] **Step 7: Commit**

```bash
git add conviction/models.py conviction/judges/pairwise.py conviction/judges/__init__.py conviction/__init__.py tests/test_robustness.py
git commit -m "feat: pairwise comparison judging mode (Phase 2)"
```

---

### Task 4: Bias controls (Phase 3)

**Files:**
- Modify: `conviction/judges/pairwise.py` (position-swap in `compare`, anti-verbosity in `_PAIRWISE_SYSTEM`)
- Modify: `conviction/judges/base.py` (anti-verbosity line in `_SYSTEM`)
- Test: `tests/test_robustness.py`

**Interfaces:**
- Changes: `PairwiseJudge.compare(self, a, b, swap: bool = True) -> PairwiseVerdict`. With `swap=True` it runs both orders `(a,b)` and `(b,a)`; consistent winner ⇒ that winner at confidence 1.0; flipped ⇒ `"tie"` at confidence 0.5 with `raw["position_bias"] = True`. Adds private `_compare_once(self, first, second) -> str` returning the original label (`"A"`/`"B"`/`"tie"`) of the winner.
- Consumes: `PAIRWISE_SCHEMA`, `_PAIRWISE_SYSTEM`, `_raw` from Task 3; `_SYSTEM` from Task 1.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_robustness.py`:

```python
from conviction.judges.base import _SYSTEM
from conviction.judges.pairwise import _PAIRWISE_SYSTEM


def test_position_swap_flags_bias_as_tie():
    # A position-biased model that always picks whatever is shown first ("A").
    # Order 1 (a,b) -> picks a; order 2 (b,a) -> picks b. Inconsistent -> tie.
    def router(system, prompt):
        return {"winner": "A", "reasoning": "first looks better", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b)            # swap defaults to True
    assert v.winner == "tie"
    assert v.confidence == 0.5
    assert v.raw.get("position_bias") is True


def test_position_swap_consistent_winner_is_confident():
    # A genuine winner: the model picks the SAME conversation regardless of position.
    # Shown order (a,b) -> "A" (=a); shown order (b,a) -> "B" (=a). Consistent -> a wins.
    def router(system, prompt):
        first_is_a = prompt.index("Conversation A") < prompt.index("Conversation B")
        # 'a' content contains "link sent"; pick whichever label carries it.
        a_is_first = prompt.index("link sent") < prompt.index("I cannot help")
        winner = "A" if a_is_first else "B"
        return {"winner": winner, "reasoning": "a resolved it", "evidence": ["turn 1"]}

    client = MockClient(router=router)
    judge = PairwiseJudge(client, metric="goal_completion", criteria="Who resolved the goal?")
    a, b = _pair()
    v = judge.compare(a, b)
    assert v.winner == "A"            # original conversation a
    assert v.confidence == 1.0


def test_anti_verbosity_instruction_present():
    assert "length" in _SYSTEM.lower()
    assert "length" in _PAIRWISE_SYSTEM.lower()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_robustness.py -q`
Expected: FAIL — `test_position_swap_flags_bias_as_tie` fails because `compare` does not yet swap (returns `winner="A"`, `confidence=1.0`).

- [ ] **Step 3: Add position-swap to `PairwiseJudge.compare`**

In `conviction/judges/pairwise.py`, replace `compare` and add `_compare_once`:

```python
    def _compare_once(self, first: Conversation, second: Conversation,
                      first_label: str, second_label: str) -> tuple[str, dict]:
        # `first` is shown as "A", `second` as "B"; map the model's pick back to
        # the caller's original labels.
        data = self._raw(first, second)
        pick = data.get("winner", "tie")
        if pick == "A":
            return first_label, data
        if pick == "B":
            return second_label, data
        return "tie", data

    def compare(self, a: Conversation, b: Conversation, swap: bool = True) -> PairwiseVerdict:
        # Original labels: a -> "A", b -> "B".
        w1, d1 = self._compare_once(a, b, "A", "B")
        if not swap:
            winner = w1 if w1 in ("A", "B") else "tie"
            evidence = d1.get("evidence", []) if isinstance(d1.get("evidence"), list) else []
            return PairwiseVerdict(metric=self.metric, winner=winner,
                                   reasoning=d1.get("reasoning", str(d1)[:500]),
                                   evidence=evidence, confidence=1.0, raw=d1)
        # Swapped order: b shown as "A", a shown as "B".
        w2, d2 = self._compare_once(b, a, "B", "A")
        consistent = w1 == w2 and w1 in ("A", "B")
        winner = w1 if consistent else "tie"
        confidence = 1.0 if consistent else 0.5
        evidence: list[str] = []
        for d in (d1, d2):
            ev = d.get("evidence", [])
            if isinstance(ev, list):
                for e in ev:
                    if e not in evidence:
                        evidence.append(e)
        return PairwiseVerdict(
            metric=self.metric,
            winner=winner,
            reasoning=d1.get("reasoning", str(d1)[:500]),
            evidence=evidence,
            confidence=confidence,
            raw={"order_ab": d1, "order_ba": d2, "position_bias": not consistent},
        )
```

- [ ] **Step 4: Add the anti-verbosity instruction to both system prompts**

In `conviction/judges/base.py`, append to the `_SYSTEM` string (inside the existing parentheses) so it ends with:

```python
    "the rubric is satisfied. You always cite the turn indices that justify your score. "
    "Judge only content against the rubric; never reward length, verbosity, confidence, or formatting."
```

In `conviction/judges/pairwise.py`, the `_PAIRWISE_SYSTEM` string already says "not swayed by length" — confirm it contains the word "length" (the test asserts this). If you reworded it, keep an explicit "never reward length/verbosity" clause.

- [ ] **Step 5: Run the tests**

Run: `python -m pytest tests/ -q`
Expected: PASS — all four Phase-3 assertions plus every prior test and the smoke fence.

- [ ] **Step 6: Commit**

```bash
git add conviction/judges/pairwise.py conviction/judges/base.py tests/test_robustness.py
git commit -m "feat: position-swap + verbosity bias controls (Phase 3)"
```

---

## Self-Review

**Spec coverage** (against `docs/superpowers/specs/2026-06-19-judge-robustness-design.md`):
- Phase 0 structured output + graceful fallback → Task 1 (`VERDICT_SCHEMA`, `complete_structured` on both clients, `_raw_verdict` capability-detect, fallback test). ✓
- Phase 1 self-consistency (`Ensemble`, median, majority pass, confidence, `temperature` plumbing) → Task 2. ✓
- Phase 2 pairwise (`PairwiseVerdict`, `PairwiseJudge.compare`, structured + fallback) → Task 3. ✓
- Phase 3 position-swap (default-on, flip ⇒ tie) + verbosity dampening (prompt clause, both system prompts) → Task 4. ✓
- New exports `Ensemble`, `PairwiseJudge`, `PairwiseVerdict`, `VERDICT_SCHEMA` → exported across Tasks 1–3. ✓
- Backward compatibility / keyless CI → every task runs `python -m pytest tests/ -q` including the untouched `tests/test_smoke.py`. ✓

**Placeholder scan:** No TBDs; every code step shows complete code.

**Type consistency:** `complete_structured(system, prompt, schema) -> dict` is identical across `MockClient`, `AnthropicClient`, and the `hasattr` call sites in `base.py` and `pairwise.py`. `Ensemble.judge` and `ConversationJudge.judge` both return `JudgeVerdict`. `PairwiseJudge.compare`/`_compare_once` use `PairwiseVerdict` and the `"A"/"B"/"tie"` label vocabulary consistently. `MockClient.complete_structured` returning a dict (or json-parsing a router string) matches what `_raw_verdict`/`_raw` consume.
