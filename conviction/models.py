"""Core data model.

The central design choice of conviction is that the unit of evaluation is the
*conversation*, not the single LLM call. Single-turn evals can pass at 92% while
users complain the bot "goes in circles" or "forgets what I just said" — because
those failures only exist across turns. So a trace here is an ordered session of
turns, and judges score the session as a whole.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


@dataclass
class Turn:
    role: Role
    content: str
    # metadata is where tool calls, latency, retrieved chunks, token counts live.
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"role": self.role.value, "content": self.content, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, d: dict) -> "Turn":
        return cls(role=Role(d["role"]), content=d["content"], metadata=d.get("metadata", {}))


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)
    id: Optional[str] = None
    # goal / persona / system_prompt typically live here for offline goldens.
    metadata: dict = field(default_factory=dict)

    def add(self, role: Role, content: str, **metadata) -> "Conversation":
        self.turns.append(Turn(role=role, content=content, metadata=metadata))
        return self

    @property
    def assistant_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == Role.ASSISTANT]

    @property
    def user_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == Role.USER]

    def transcript(self, include_system: bool = False, number: bool = True) -> str:
        """Render the conversation as a transcript for a judge to read.

        Turns are numbered so judges can cite evidence by turn index — this is
        how we force *grounded* verdicts instead of vibes.
        """
        lines = []
        i = 0
        for t in self.turns:
            if t.role == Role.SYSTEM and not include_system:
                continue
            label = t.role.value.upper()
            prefix = f"[{i}] " if number else ""
            lines.append(f"{prefix}{label}: {t.content}")
            i += 1
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"id": self.id, "metadata": self.metadata, "turns": [t.to_dict() for t in self.turns]}

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        return cls(
            id=d.get("id"),
            metadata=d.get("metadata", {}),
            turns=[Turn.from_dict(t) for t in d.get("turns", [])],
        )

    @classmethod
    def load(cls, path: str) -> "Conversation":
        with open(path) as f:
            return cls.from_dict(json.load(f))


@dataclass
class JudgeVerdict:
    metric: str
    score: float           # normalized 0..1
    passed: bool
    reasoning: str
    evidence: list[str] = field(default_factory=list)   # e.g. ["turn 4 contradicts turn 1"]
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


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
