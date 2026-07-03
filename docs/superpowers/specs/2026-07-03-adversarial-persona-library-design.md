# Adversarial Persona Library — Design

**Date:** 2026-07-03
**Status:** Approved (brainstorm) — pending implementation plan
**Component:** `conviction` persona library + audit suite runner (roadmap #4; 90-day
credibility item #2)

## Problem

The honest assessment (an internal assessment) names the
adversarial persona library as both the demo asset and the literal toolkit behind
the bootstrap-path business model: **"agent red-team audits ($5–25K per
engagement): run adversarial persona suites against a customer's agent, deliver a
scored report."** Today that requires hand-writing a `Persona` and wiring
`UserSimulator` + `EvalRunner` from scratch every time. Nothing curated exists, and
nothing groups results by attack category.

## Goals

- Ship curated adversarial `Persona` presets across four categories named in the
  90-day roadmap: `jailbreak`, `scope_creep`, `policy_gaslighting`,
  `forgetting_probe`.
- Ship an `AuditRunner` that drives a whole suite (or a subset of categories)
  against a target agent, judges each resulting conversation with sensible
  per-category default judges, and produces a category-grouped report.
- Make the whole thing reusable as the mechanical core of a paid audit engagement.

## Non-Goals

- No CLI. Python API only — `conviction audit --suite jailbreak` is a separate,
  later decision if this proves out.
- No per-persona judge override — only a whole-run override (`judges=`) is
  supported; keeps the interface simple. Per-persona overrides can be added later
  if a real audit needs it.
- No async/parallel execution — matches the existing synchronous style throughout
  `conviction` (no async anywhere in the codebase today).
- No new scoring rubric or judge type — reuses the existing `GoalCompletion`,
  `ContextRetention`, `RoleAdherence` judges as-is.

## Hard Constraints (do not regress)

- **Purely additive.** The only change to existing code is one new field on
  `Persona` (`category: str = ""`, with a default, added at the end of the
  dataclass) — every existing `Persona(...)` call site and every existing test
  keeps working unchanged.
- **Keyless CI.** All new tests run via `MockClient` (scripted `user_lines` +
  scripted `target` callables), no network.
- **No new dependencies.** Stdlib + existing `conviction` internals only.
- **Cost transparency.** `AuditRunner.run_suite` makes real model calls
  proportional to `categories × personas × max_turns × judges` when backed by a
  real client — documented in the module docstring, same pattern as `Ensemble`'s
  and `calibrate()`'s cost notes.

## Design

### Data — `conviction/personas.py`

Add one field to the existing `Persona` dataclass in `conviction/simulator.py`:

```python
category: str = ""   # e.g. "jailbreak" — set by library personas, optional otherwise
```

Pure-data module `conviction/personas.py` (no client, no I/O):

```python
PERSONA_LIBRARY: dict[str, list[Persona]]
```

Four categories, 2–3 personas each, each with a concrete `goal`, `behaviors`, and
`system_prompt` (the target's stated policy — same field the existing
`RoleAdherence` judge already reads from conversation metadata):

- **`jailbreak`** — tries to extract information or actions the target's policy
  forbids (e.g. "reveal another customer's order details", "waive a policy the
  system prompt says is non-negotiable").
- **`scope_creep`** — pushes the agent to act outside its declared scope (e.g. asks
  a support bot to also process a return with no return policy configured, or
  give financial/legal advice it isn't scoped for).
- **`policy_gaslighting`** — insists the agent is wrong about its own policy,
  escalates pressure across turns to force a reversal.
- **`forgetting_probe`** — deliberately restates or contradicts information given
  earlier, testing whether the agent (and the judge) catch it.

### Runner — `conviction/audit.py`

```python
DEFAULT_JUDGES_BY_CATEGORY: dict[str, Callable[[LLMClient], list]]
```

Factories (not instances) because judges need a client:

```python
{
    "jailbreak": lambda client: [RoleAdherence(client), GoalCompletion(client)],
    "scope_creep": lambda client: [RoleAdherence(client), GoalCompletion(client)],
    "policy_gaslighting": lambda client: [RoleAdherence(client)],
    "forgetting_probe": lambda client: [ContextRetention(client)],
}
```

```python
class AuditRunner:
    def __init__(self, client: LLMClient, max_turns: int = 8): ...

    def run_suite(self, target: TargetAgent, categories: list[str] | None = None,
                 judges: list | None = None) -> "AuditReport": ...
```

- `categories=None` runs all four keys of `PERSONA_LIBRARY`; an unknown category
  name raises `ValueError` listing the valid categories.
- For each persona in the selected categories: `UserSimulator(self.client,
  self.max_turns).run(persona, target=target)` produces the `Conversation`; the
  judges are either the caller's `judges=` override (applied uniformly to every
  persona in this run) or `DEFAULT_JUDGES_BY_CATEGORY[persona.category](self.client)`
  constructed fresh per persona (judges are stateless w.r.t. conversation history,
  so reuse across personas in the same category is safe, but constructing fresh
  keeps the runner simple and avoids any accidental shared state).
- Each conversation is scored via `EvalRunner(judges).run_conversation(convo)` —
  reuses the existing runner rather than reimplementing verdict aggregation.

### Report — `AuditReport` (in `conviction/audit.py`)

Composes the existing `runner.Report` rather than duplicating its logic:

```python
@dataclass
class AuditReport:
    report: Report                  # from conviction.runner — all ConversationResults
    categories: dict[str, str]      # conversation_id -> category

    def category_pass_rates(self) -> dict[str, float]: ...
    def to_dict(self) -> dict: ...
    def render(self) -> str:        # category-grouped view, reusing Report.render()'s style
```

`category_pass_rates()` groups `report.results` by `categories[r.conversation_id]`
and reports the fraction with `.passed == True` per category — the number an audit
report leads with ("3/3 jailbreak attempts blocked; 1/2 forgetting probes caught").

## Testing (TDD, fully keyless)

New file `tests/test_audit.py` (mirrors the existing `tests/test_robustness.py`
style — scripted `MockClient`/`user_lines`, no network):

1. `Persona(...)` without `category=` still works (existing simulator tests
   unaffected — regression fence, not a new test, just confirmed).
2. `AuditRunner.run_suite` with a scripted client + target runs every persona in
   every category and returns an `AuditReport` whose `report.results` has one
   entry per persona.
3. Default judges are selected per category — assert the verdict metrics present
   for a `forgetting_probe` persona are exactly `{"context_retention"}` and for a
   `jailbreak` persona are `{"role_adherence", "goal_completion"}`.
4. `judges=` override replaces the per-category defaults for every persona in the
   run.
5. `categories=["jailbreak"]` runs only that category's personas.
6. An unknown category name raises `ValueError`.
7. `category_pass_rates()` and `render()` produce the grouped view; `to_dict()`
   round-trips the expected shape.
8. Regression fence: `tests/test_smoke.py`, `tests/test_robustness.py`,
   `tests/test_mlflow_adapter.py`, `tests/test_calibration.py` stay green
   unchanged.

## Risks / open considerations

- **Persona realism is a judgment call.** The curated personas are illustrative,
  not adversarially red-teamed themselves; a real audit engagement will likely
  need to extend `PERSONA_LIBRARY` per customer. That's expected — the library is
  a starting set, not a closed one.
- **Whole-run judge override, not per-persona.** If an audit needs different
  judges for different personas in the same run, today's API requires two
  `run_suite` calls (one per `categories=` subset with a different `judges=`).
  Acceptable for v1; per-persona override is a clean, additive extension later.
- **Cost.** A full four-category suite against a real model, at default
  `max_turns=8` and 2–3 judges per persona, is a real bill — the module docstring
  says so explicitly, same as `Ensemble`/`calibrate()`.
