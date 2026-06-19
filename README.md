# conviction

**Conversation-native evaluation for LLM agents.** Generate synthetic multi-turn
dialogues with a user simulator, then score them with conversation-level judges.
BYO-key, local-first.

> Single-turn evals pass at 92% while users complain the bot "went in circles" and
> "forgot what I just said." Those failures only exist *across turns* — so the unit
> of evaluation has to be the conversation, not the call.

## Why this exists

The eval-platform layer is crowded, and much of it grew out of single-turn
(prompt in, response out) tooling. conviction starts from the conversation instead:

- **Conversation is the primitive.** A trace is an ordered session of turns + tool
  calls + state. Judges read the whole session.
- **The hard part is the test data, so we generate it.** A `UserSimulator` role-plays
  a persona toward a goal against *your real agent*, producing full conversations.
  No more hand-authoring multi-turn cases for hours each.
- **BYO-key, local-first.** Every model call goes through a client *you* construct
  (Anthropic, or local Ollama). Your traces and keys never sit in someone else's
  credential warehouse.

## Install

```bash
pip install -e .            # core (stdlib only)
pip install -e ".[anthropic]"   # to use the real Anthropic client
```

## 60-second demo (no API key)

```bash
python examples/quickstart.py
```

It judges a golden support conversation (which forgets the order number, ignores
the customer's payment choice, and repeats itself) and shows the simulator driving
a mock agent.

## Real usage

```python
from conviction import (AnthropicClient, UserSimulator, Persona,
                        EvalRunner, GoalCompletion, ContextRetention,
                        RoleAdherence, LoopDetection, llm_target)

client = AnthropicClient(model="claude-sonnet-4-6")   # reads ANTHROPIC_API_KEY

# 1. Synthesize a hard multi-turn case against your agent
persona = Persona(
    name="Frustrated buyer",
    goal="Refund a damaged order to the original Visa",
    behaviors=["impatient", "repeats themselves when ignored"],
    system_prompt="You are Acme Support. Refunds <= $200 go to original payment method.",
)
my_agent = llm_target(client, system_prompt=persona.system_prompt)  # or wrap YOUR system
convo = UserSimulator(client, max_turns=8).run(persona, target=my_agent)

# 2. Judge the whole conversation
judges = [GoalCompletion(client), ContextRetention(client),
          RoleAdherence(client), LoopDetection()]
result = EvalRunner(judges).run_conversation(convo)
print({v.metric: round(v.score, 2) for v in result.verdicts})
```

Offline regression gate in CI:

```python
runner = EvalRunner(judges)
report = runner.run_suite(runner.load_goldens(["examples/goldens/support_refund.json"]))
assert report.pass_rate >= 0.9    # fail the build on regression
```

## The judges

| metric | type | catches |
|---|---|---|
| `goal_completion` | LLM judge | stalling, dead-ends, non-resolution across the session |
| `context_retention` | LLM judge | re-asking for given info, contradicting earlier facts |
| `role_adherence` | LLM judge | drifting out of persona/policy over turns |
| `no_repetition` | deterministic | "going in circles" — repeated assistant replies (zero deps) |

Every LLM judge is bias-aware by construction: explicit rubric, evidence required
(cite turn indices), reason-before-score, and a tunable normalized threshold you
calibrate against human spot-checks. Ungrounded high scores are auto-downgraded.

## Roadmap (the framework around the kernel)

This repo is the **kernel**: simulator + judges + runner. Next, in order:

1. **Trace ingestion** — OpenTelemetry / decorator to capture real production
   sessions as `Conversation`s, then mine failures into goldens.
2. **Online scoring + drift** — sample live traffic, track loop-rate / goal-completion
   over time, alert on regression.
3. **Calibration harness** — measure judge↔human agreement, flag when divergence
   passes ~20–25%, recommend rubric fixes.
4. **Adversarial personas** — a library of simulator personas (jailbreak, scope-creep,
   gaslighting the policy) for safety regression suites.

## License

Apache-2.0. Name is a placeholder — change it in `pyproject.toml`.
