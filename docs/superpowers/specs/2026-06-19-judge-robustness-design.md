# Judge Robustness Package — Design

**Date:** 2026-06-19
**Status:** Approved (brainstorm) — pending implementation plan
**Component:** `conviction` LLM-as-a-judge kernel

## Problem

`conviction` already ships a principled LLM-as-a-judge kernel: a `ConversationJudge`
base with four bias mitigations (explicit rubric, evidence-required-or-downgrade,
reason-before-score, calibrated normalized threshold), three LLM judges
(`GoalCompletion`, `ContextRetention`, `RoleAdherence`), one deterministic judge
(`LoopDetection`), a provider-agnostic `LLMClient`, a `UserSimulator`, and an
`EvalRunner`.

But the *quality and trustworthiness of the judges themselves* has known gaps:

1. **Fragile output.** Verdicts are produced as free text and recovered with
   `_safe_json()`. A malformed reply degrades to a zero-score verdict — silent and
   unreliable.
2. **Single-sample variance.** Each judge call is one sample. LLM judges are noisy;
   a single draw can flip a pass/fail with no confidence signal.
3. **Absolute-score drift.** Only 0–5 absolute scoring exists. Regression and
   model-A-vs-B questions ("did this change make the bot better?") are better answered
   by direct comparison, which is also less prone to score drift.
4. **Position / verbosity bias.** Comparative judging has well-documented position
   bias; scoring judges over-reward verbosity. Neither is currently mitigated beyond
   a generic system instruction.

This work hardens the judges along all four axes. It deepens the kernel (more
trustworthy judges) rather than widening it (more metrics).

## Goals

- Reliable structured verdicts where the provider supports it, with graceful fallback
  everywhere else.
- A confidence signal and reduced variance via self-consistency.
- A pairwise (A-vs-B) judging mode for regression/comparison.
- Position-swap and verbosity-dampening bias controls.

## Non-Goals

- New metric coverage (faithfulness, safety, tool-use correctness) — separate effort.
- A calibration harness (judge↔human agreement) — roadmap item #3, separate effort.
- Custom/declarative judge authoring — separate effort.

## Hard Constraints (do not regress)

- **Provider-agnostic, BYO-key, local-first.** Every model call goes through a client
  the user constructs. No new mandatory protocol surface that breaks Ollama/custom
  clients.
- **Keyless CI.** The whole pipeline must run with `MockClient`, no network, no key.
- **Backward compatibility.** All four features are opt-in. Existing public API and
  `tests/test_smoke.py` stay green. `GoalCompletion(client)` etc. behave as before
  except they transparently use structured output when the client supports it.

## Design

Delivered in four dependency-ordered phases. Each phase is gated by tests before the
next begins (TDD).

### Phase 0 — Structured output (foundational)

Extend the `LLMClient` protocol with an **optional** capability:

```python
class LLMClient(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...
    # optional, capability-detected at call sites:
    def complete_structured(self, system: str, prompt: str, schema: dict) -> dict: ...
```

- **`AnthropicClient.complete_structured`** — force a single tool call whose
  `input_schema` *is* the verdict schema, and return the tool-call input dict.
  Provider-guaranteed valid JSON, no parsing. (Implementation must consult the
  `claude-api` skill for the exact tool-use request shape and model ids.)
- **`MockClient.complete_structured`** — return the canned verdict dict directly, so
  the structured path is exercised keylessly in CI. A flag (e.g.
  `MockClient(structured=False)`) disables it so the *fallback* path is also testable.
- **`OllamaClient` / custom clients** — do not implement the method; they fall back.

A module-level `VERDICT_SCHEMA` describes the scoring verdict:
`{"reasoning": str, "evidence": [str], "score": int 0..max_score}`.

`ConversationJudge.judge` becomes capability-detecting:

```python
if hasattr(self.client, "complete_structured"):
    data = self.client.complete_structured(_SYSTEM, self._prompt(convo), VERDICT_SCHEMA)
else:
    data = _safe_json(self.client.complete(_SYSTEM, self._prompt(convo)))
```

The rest of `judge()` (normalize, evidence-downgrade, build `JudgeVerdict`) is
unchanged. Output is an identical `JudgeVerdict` on either path.

### Phase 1 — Self-consistency / ensemble

A composable wrapper, not a change to the base judge:

```python
class Ensemble:
    def __init__(self, judge, samples: int = 3): ...
    def judge(self, convo) -> JudgeVerdict:  # same interface as any judge
```

- Calls the wrapped `judge.judge(convo)` `samples` times and aggregates:
  - **score** = median of the normalized sample scores.
  - **passed** = majority vote of the samples' `passed`.
  - **confidence** = agreement metric, `1 − normalized stdev` of the scores
    (1.0 when all samples agree), stored in `raw["confidence"]`.
  - **evidence** = deduped union across samples.
  - **reasoning** = the reasoning of the sample nearest the median.
  - **raw** = `{"samples": [...all verdicts...], "confidence": ...}`.
- Variance requires temperature > 0, so add an optional `temperature` to
  `AnthropicClient` (default preserves current behavior). Deterministic clients
  (Mock at fixed verdict) yield confidence 1.0 — correct and harmless.
- Composes with `EvalRunner` unchanged, because `Ensemble` exposes `.judge()`.

### Phase 2 — Pairwise comparison mode

New verdict type and judge for A-vs-B:

```python
@dataclass
class PairwiseVerdict:
    metric: str
    winner: str        # "A" | "B" | "tie"
    reasoning: str
    evidence: list[str]
    confidence: float
    raw: dict

class PairwiseJudge:
    def __init__(self, client, metric: str, criteria: str): ...
    def compare(self, a: Conversation, b: Conversation) -> PairwiseVerdict: ...
```

- Reuses the existing rubric `criteria` (a pairwise variant can be built from any
  scoring judge's `metric`/`criteria`).
- Prompt presents both transcripts labeled **A** and **B**, forces reason-before-
  winner, and uses structured output (winner enum) with the same capability-detect /
  fallback pattern as Phase 0.

### Phase 3 — Bias controls

- **Position-swap (pairwise, default-on).** `compare` runs both orders `(A,B)` and
  `(B,A)`. Consistent winner → confident verdict. Flipped winner → `"tie"` flagged in
  `raw` as position-bias, with reduced confidence. A `swap: bool = True` arg allows
  disabling for cost. This is the core debiasing win.
- **Verbosity / self-preference dampening.** Add an explicit anti-length instruction
  to the judge system prompt (both scoring `_SYSTEM` and the pairwise system prompt):
  judge content against the rubric, never reward length, confidence, or formatting.

## Public API changes

New exports from `conviction`:

- `Ensemble`
- `PairwiseJudge`
- `PairwiseVerdict`
- `VERDICT_SCHEMA`

No removals. No signature changes to existing symbols.

## Testing (TDD, fully keyless)

All via `MockClient` (extended with `complete_structured` and a `router` for varying
per-call scores). Add a test before each behavior:

1. **Structured path** — a client with `complete_structured` → judge uses it, no
   parsing, correct `JudgeVerdict`.
2. **Fallback path** — a client *without* the method (or `structured=False`) → the
   existing `complete()` + `_safe_json()` path still works. Existing
   `test_llm_judge_pipeline_runs_keyless` remains green.
3. **Ensemble** — router returns varying scores → median score and confidence are
   correct; majority vote sets `passed`; evidence is unioned.
4. **Pairwise** — router returns a winner per order → consistent orders yield that
   winner; flipped orders yield `"tie"` flagged as position bias.
5. **Bias prompt** — assert the anti-verbosity instruction is present in the scoring
   and pairwise system prompts.
6. **Regression fence** — all existing smoke tests stay green.

## Risks / open considerations

- **Cost.** Ensemble multiplies calls by `samples`; pairwise position-swap doubles
  calls. Both are opt-in and documented as cost trade-offs; defaults are conservative
  (`samples=3`, swap on but single judge).
- **Ollama structured output.** Out of scope here (falls back to text). A future
  enhancement could use Ollama's JSON `format` parameter.
- **Temperature plumbing.** Added only to `AnthropicClient` construction; the protocol
  stays minimal (no per-call temperature argument).

## Implementation order

Phase 0 → 1 → 2 → 3. Phase 0 unblocks reliable output for every later phase; Phase 3
depends on Phase 2's pairwise mode. Each phase ships with its tests green before the
next starts.
