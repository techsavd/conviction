"""Shared CLI plumbing for the use-case examples (not a public API)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Optional

# Allow `python examples/use_cases/xx.py` from a source checkout without installing.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from conviction import AnthropicClient, OllamaClient  # noqa: E402


@dataclass
class Mode:
    kind: str                 # "keyless" | "ollama" | "anthropic"
    model: Optional[str]
    client: Any               # a real LLMClient, or None in keyless mode

    @property
    def real(self) -> bool:
        return self.client is not None

    @property
    def name(self) -> str:
        return self.kind if self.model is None else f"{self.kind}:{self.model}"


def add_common_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ollama", metavar="MODEL",
                       help="use a local Ollama model for the LLM roles (e.g. llama3.2:latest)")
    group.add_argument("--anthropic", metavar="MODEL",
                       help="use the Anthropic API (reads ANTHROPIC_API_KEY) for the LLM roles")
    parser.add_argument("--json", metavar="PATH", help="write the report dict to this JSON file")


def add_limit_arg(parser: argparse.ArgumentParser, what: str) -> None:
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help=f"cap the number of {what} (useful for slow local models)")


def resolve_mode(args: argparse.Namespace) -> Mode:
    if args.ollama:
        return Mode("ollama", args.ollama, OllamaClient(model=args.ollama))
    if args.anthropic:
        try:
            return Mode("anthropic", args.anthropic, AnthropicClient(model=args.anthropic))
        except ImportError:
            raise SystemExit("--anthropic needs the SDK: pip install anthropic")
    return Mode("keyless", None, None)


def banner(script: str, mode: Mode, detail: str) -> None:
    print(f"[{script}] mode: {mode.name} | {detail}")


def write_json(path: Optional[str], report: dict) -> None:
    if path:
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"report written to {path}")
