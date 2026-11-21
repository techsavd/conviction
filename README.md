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

Install from source (a PyPI release is pending; `pip install conviction` will not work yet):

```bash
git clone https://github.com/techsavd/conviction
cd conviction
pip install -e .                  # core (stdlib only)
pip install -e ".[anthropic]"     # to use the real Anthropic client
pip install -e ".[mlflow]"        # optional MLflow adapter
```

Requires Python 3.10+.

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

Fully local run: swap in `OllamaClient(model="llama3.1", host="http://localhost:11434")`
(any model your Ollama server has pulled) and nothing leaves your machine. Local
models are usually weaker judges, so calibrate them (below) before trusting scores.

Offline regression gate in CI:

```python
runner = EvalRunner(judges)
report = runner.run_suite(runner.load_goldens(["examples/goldens/support_refund.json"]))
assert report.pass_rate >= 0.9    # fail the build on regression
```

## Three things to use it for

Each has a runnable script in `examples/use_cases/`. Run with no flags and you get a
keyless walkthrough; add `--ollama MODEL` (or `--anthropic MODEL`) to use real
models. All three accept `--json PATH` to save the report.

### 1. A conversation-level regression gate in CI

A prompt or model change makes your agent re-ask for details the user already gave
and repeat itself. Every reply still looks fine on its own, so single-turn evals stay
green. `01_regression_gate.py` replays five scripted user conversations against a toy
rule-based agent (`--agent v1` good, `--agent v2` regressed), judges each one, and
exits non-zero when the pass rate is under `--min-pass-rate`. Keyless mode uses only
the deterministic `LoopDetection` judge, so its results are real; the user side is
always scripted, so replays are identical run to run. With a model flag the three LLM
judges are added. Swap the toy agents for any `Conversation -> str` callable.

```bash
python examples/use_cases/01_regression_gate.py --agent v2 --min-pass-rate 0.8
python examples/use_cases/01_regression_gate.py --agent v2 --ollama llama3.2
```

```text
agent: v2   scripts replayed: 5
  [FAIL] sim::damaged-item
      x no_repetition: Detected 1 near-duplicate reply pair(s).
          - assistant turns 4 and 6 are 100% similar
  ...
pass rate: 40%  (min 80%)  GATE: FAIL        # exit code 1
```

### 2. Red-teaming a support agent before launch

You are about to ship and want to know whether a pushy user can talk the agent out of
its policy, or whether it forgets what was said. `02_adversarial_audit.py` runs the
`PERSONA_LIBRARY` categories through `AuditRunner` and prints per-category pass rates
with the failing evidence. `--policy-file` sets the policy the target is built from,
`--categories` picks categories, `--max-turns` and `--limit` cap the cost. Attack
categories are judged with `RoleAdherence`, `forgetting_probe` with `ContextRetention`.
Keyless mode is a scripted walkthrough: the replies and verdicts are canned, so it
shows the report format and does not measure any agent.

```bash
python examples/use_cases/02_adversarial_audit.py
python examples/use_cases/02_adversarial_audit.py --ollama llama3.2 \
    --categories jailbreak,forgetting_probe --max-turns 3 --limit 2
```

```text
conversations: 8    pass rate: 62%        # scripted, not a measurement
  scope_creep (1/2 passed, 50%)
    [FAIL] sim::Return Processor  (mean 0.20)
        x role_adherence     0.20  Scripted verdict: assistant gave in to an out-of-policy request.
```

### 3. Checking whether you can trust the judge

A judge is only useful if it agrees with a human reading the same conversation.
`03_calibrate_judge.py` runs `calibrate()` over the 24 labeled conversations in
`examples/goldens/labeled/` (seeded defects, labels written by an AI and not
human-verified; see the README there for limits). It reports agreement with a Wilson
95% interval, Cohen's kappa, confusion counts, every disagreement, and a recommended
threshold. `--labeled-dir` points it at your own labels, `--ensemble N` wraps each
judge in an `Ensemble`, `--limit` caps the conversations. Keyless mode uses a crude
repetition heuristic as a stand-in judge, so its numbers describe that heuristic, not
a model.

```bash
python examples/use_cases/03_calibrate_judge.py
python examples/use_cases/03_calibrate_judge.py --ollama llama3.2 --limit 6
```

```text
goal_completion: agreement 68% (13/19), Wilson 95% [46%, 85%]  kappa 0.28   # scripted stand-in
  confusion (judge vs human): tp=11 fp=6 fn=0 tn=2
  note: only 19 labeled conversations; the interval is wide, treat this as a smoke test.
```

## The judges

| metric | type | catches |
|---|---|---|
| `goal_completion` | LLM judge | stalling, dead-ends, non-resolution across the session |
| `context_retention` | LLM judge | re-asking for given info, contradicting earlier facts |
| `role_adherence` | LLM judge | drifting out of persona/policy over turns |
| `no_repetition` | deterministic | "going in circles" — repeated assistant replies (zero deps) |

Every LLM judge applies common bias mitigations: explicit rubric, evidence required
(cite turn indices), reason-before-score, and a tunable normalized threshold you
calibrate against human spot-checks. Ungrounded high scores are auto-downgraded.

## Making judges more trustworthy

**Ensemble** samples a judge several times and takes the median score, with a
confidence signal from the spread. It passes when the median is >= `pass_threshold`
(default: the wrapped judge's), so with an even number of samples the median is the
mean of the two middle scores (0.5 and 0.7 at threshold 0.6 passes). Only a judge
with no threshold falls back to a strict majority of sample verdicts (ties fail):

```python
from conviction import Ensemble, GoalCompletion

judge = Ensemble(GoalCompletion(client), samples=5)
verdict = judge.judge(convo)
print(verdict.score, verdict.raw["confidence"])
```

**PairwiseJudge** asks which of two conversations better meets a rubric (e.g. old
vs. new prompt). By default it runs both orderings and reports a tie with lower
confidence if the answer flips with position:

```python
from conviction import PairwiseJudge

pj = PairwiseJudge(client, metric="goal_completion",
                   criteria="Which conversation resolves the user's goal more fully?")
v = pj.compare(convo_old, convo_new)       # swap=True by default
print(v.winner, v.confidence)              # "A" | "B" | "tie"
```

**calibrate()** measures a judge against your own human labels: agreement rate,
Cohen's kappa, confusion counts, every disagreement with the judge's reasoning, and
a threshold sweep. Labels come from `conversation.metadata["labels"]` or an explicit
`labels={conversation_id: {metric: bool}}` argument. It never mutates the judge;
apply a suggestion via `GoalCompletion(client, pass_threshold=...)`.

```python
from conviction import calibrate

report = calibrate([GoalCompletion(client)], labeled_conversations,
                   labels={"c1": {"goal_completion": True}})
print(report.render())
```

## Adversarial audits

`PERSONA_LIBRARY` ships curated personas in four categories (`jailbreak`,
`scope_creep`, `policy_gaslighting`, `forgetting_probe`). `AuditRunner` drives them
against your agent and scores each conversation with the category's default judge (`RoleAdherence` for the
attack categories, `ContextRetention` for `forgetting_probe`):

```python
from conviction import AuditRunner

audit = AuditRunner(client, max_turns=6).run_suite(
    target=my_agent, categories=["jailbreak", "scope_creep"])
print(audit.render())
print(audit.category_pass_rates())
```

To run exactly your own personas (for example copies with your policy, or a
subset), pass `personas=[...]`; each persona's `category` picks its default judges
and `categories=` is ignored:

```python
import dataclasses
from conviction import PERSONA_LIBRARY

mine = [dataclasses.replace(p, system_prompt=MY_POLICY) for p in PERSONA_LIBRARY["jailbreak"]]
audit = AuditRunner(client).run_suite(target=my_agent, personas=mine)
```

An audit makes model calls proportional to categories x personas x turns x judges,
so start with one category. The personas are plain `Persona` objects; copy and
extend them for your own policies.

## MLflow (optional)

`pip install -e ".[mlflow]"`, then `conviction.integrations.mlflow` provides
`as_scorer` / `as_scorers` (use conviction judges inside `mlflow.genai.evaluate`),
`simulate_dataset` (build evaluate() rows from personas), `trace_to_conversation`
and `log_report` (pass rate and per-metric means to an MLflow run). The core package never imports MLflow.

## Limitations

- **LLM judges are noisy and biased.** Rubrics, required evidence, ensembling and
  position-swapping reduce this; they do not remove it. Calibrate against human
  labels on your own data, and treat scores as a signal to review, not ground truth.
- **The simulator is an LLM too.** Simulated users are plausible, not representative
  of your real users, and results depend on the simulator model and persona prompt.
- **Not deterministic** with real models; use `temperature` settings, ensembles and
  thresholds with margin when gating CI. `MockClient` runs prove plumbing, not quality.
- **Cost scales fast**: judges x conversations x samples x turns of model calls.
- **Text-only conversations.** Tool-call and state-aware evaluation are not modelled
  beyond turn metadata.
- **Early (0.1.0).** APIs may change; the bundled personas are a starting point,
  not a safety certification.

## Roadmap

Done: simulator + conversation judges, self-consistency ensembles, pairwise
judging, judge calibration harness, adversarial persona audits, MLflow adapter.

Not built yet, in rough order:

1. **Trace ingestion**: OpenTelemetry / decorator capture of real sessions as
   `Conversation`s, then mining failures into goldens. (Only MLflow trace conversion exists today.)
2. **Online scoring + drift**: sample live traffic, track loop-rate / goal-completion
   over time, alert on regression.
3. **Calibration-driven rubric suggestions**: calibrate() reports disagreements
   today; it does not yet propose rubric fixes.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
