"""Provider-agnostic LLM access.

Everything that touches a model goes through the LLMClient protocol. Two reasons:

1. Trust posture. conviction never owns your keys. You construct the client with
   your own key (or point it at a local Ollama), so your keys stay with you and
   your traces go only to the model provider you chose.
2. Testability. Judges and the simulator depend on the *protocol*, so a MockClient
   lets the whole pipeline run in CI with no network and no key.
"""

from __future__ import annotations

import json
from typing import Protocol, Optional, Callable


class LLMClient(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class AnthropicClient:
    """Real client. Bring your own key via arg or ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None,
                 max_tokens: int = 1024, temperature: Optional[float] = None):
        # Imported lazily so the package installs/imports without the SDK present.
        import os
        from anthropic import Anthropic
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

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

    def complete_structured(self, system: str, prompt: str, schema: dict) -> dict:
        kwargs = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
            **kwargs,
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return json.loads(text)


class OllamaClient:
    """Local model client. Same protocol — keeps everything on your infra."""

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host

    def complete(self, system: str, prompt: str) -> str:  # pragma: no cover (needs local server)
        import urllib.request
        body = json.dumps({
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "stream": False,
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())["response"]


class MockClient:
    """Deterministic, keyless client for tests and demos.

    Routes by intent: judge prompts (which ask for JSON) get a canned verdict;
    user-simulator prompts get the next scripted user line. Good enough to prove
    the orchestration end-to-end without a model.
    """

    def __init__(self, user_lines: Optional[list[str]] = None,
                 verdict: Optional[dict] = None,
                 router: Optional[Callable[[str, str], str]] = None):
        self._user_lines = list(user_lines or [])
        self._verdict = verdict or {
            "score": 3, "max": 5, "reasoning": "Mock verdict.",
            "evidence": ["turn 0"],
        }
        self._router = router

    def complete(self, system: str, prompt: str) -> str:
        if self._router:
            return self._router(system, prompt)
        if "Respond with ONLY a JSON object" in prompt or "JSON" in prompt and "score" in prompt:
            return json.dumps(self._verdict)
        if self._user_lines:
            return self._user_lines.pop(0)
        return "[mock] (no scripted line remaining)"

    def complete_structured(self, system: str, prompt: str, schema: dict) -> dict:
        if self._router:
            out = self._router(system, prompt)
            return json.loads(out) if isinstance(out, str) else out
        # _user_lines is a text-completion concept; the structured path always returns _verdict.
        return dict(self._verdict)
