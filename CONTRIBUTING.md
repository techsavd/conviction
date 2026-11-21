# Contributing

Thanks for helping. conviction is small on purpose: a stdlib-only core, with
providers and integrations as optional extras.

## Setup

```bash
git clone https://github.com/techsavd/conviction
cd conviction
python -m pip install -e ".[dev]"
python -m pytest -q
```

The test suite needs no API keys or network; model calls use `MockClient`.
Python 3.10+ is supported (CI runs 3.10 to 3.13). Building from source needs `setuptools>=77` (build isolation fetches it).

## Guidelines

- **Keep the core dependency-free.** Anything needing a third-party package belongs
  in `conviction/integrations/` behind an optional extra, imported lazily. A test
  guards that the core never imports MLflow.
- **Add a test with every behaviour change.** Prefer deterministic tests via
  `MockClient`; never require a real model or key in the suite.
- **Judges depend on the `LLMClient` protocol** (`complete(system, prompt) -> str`,
  optionally `complete_structured`). Don't couple them to a provider.
- **No unsourced claims** in docs or docstrings, especially about named companies,
  and no benchmark numbers that did not come from a run you can describe (command and model).
- Design notes live in `docs/superpowers/` (specs and plans); a short spec for
  larger features is appreciated before the code.

## Pull requests

Keep them focused, describe the why, and make sure `python -m pytest -q` passes.
By contributing you agree your work is licensed under Apache-2.0.
