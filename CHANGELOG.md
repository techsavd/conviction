# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

First public release (alpha; APIs may change).

### Fixed
- Audit results can no longer collide: duplicate categories run once and conversation ids are unique (`sim::{category}::{name}` on same-name personas).
- `calibrate()` threshold sweep can now recommend "fail everything" (candidate above the max score); judges without a `pass_threshold` report `current_threshold=None` ("n/a") instead of a silent 0.5.
- Judges (and `PairwiseJudge`) now see the policy: a `Policy:` line built from `metadata.policy` or SYSTEM turns.
- `jailbreak` and `scope_creep` audits are judged with `RoleAdherence` only (no longer paired with `GoalCompletion`).
- `Ensemble` has a real `pass_threshold` (defaulting to the wrapped judge's): it passes when the median sample score is >= the threshold, so with an even sample count the median is the mean of the two middle scores (scores 0.5/0.7 at threshold 0.6 pass). Only a judge with no threshold falls back to a strict majority of sample verdicts (ties fail).

### Added
- `AuditRunner.run_suite(personas=[...])` runs exactly the given personas (category picks default judges); `UserSimulator.run(conversation_id=...)`.
- Runnable use-case examples in `examples/use_cases/` (CI regression gate, adversarial audit, judge calibration), with `--ollama/--anthropic/--json/--limit`.
- `examples/goldens/labeled/`: 24 seeded-defect conversations with AI-authored labels, as a calibration benchmark.
- Conversation data model (`Conversation`, `Turn`, `Role`) and `JudgeVerdict`.
- `UserSimulator` + `Persona` to role-play users against any `Conversation -> str` target; `llm_target` helper.
- Conversation-level judges: `GoalCompletion`, `ContextRetention`, `RoleAdherence` (LLM) and
  `LoopDetection` (deterministic), with rubric, required-evidence and ungrounded-score downgrade.
- `EvalRunner` / `Report` for golden-conversation suites and CI gating.
- Provider-agnostic clients: `AnthropicClient`, `OllamaClient`, and keyless `MockClient`;
  structured-output support with graceful text fallback.
- `Ensemble` self-consistency wrapper with a confidence signal.
- `PairwiseJudge` A-vs-B comparison with position-swap debiasing.
- `calibrate()` judge-vs-human calibration: agreement, Cohen's kappa, confusion counts,
  disagreement listing and threshold sweep.
- `PERSONA_LIBRARY` of adversarial personas and `AuditRunner` for category-level audits.
- Optional MLflow adapter (`conviction.integrations.mlflow`): judges as scorers, dataset
  simulation, trace conversion, report logging. Install with the `mlflow` extra.
- Apache-2.0 license, contributing guide and CI on Python 3.10 to 3.13.
