"""Synthetic multi-turn conversation generation — the user simulator.

Building multi-turn test data by hand is the most underrated cost in agent eval: a
single good case (task + environment + expected trajectory) can take *hours*. The
simulator collapses that. You describe a user — a persona, a goal, optional
adversarial behaviors — and it role-plays that user against your real agent for N
turns, producing a full Conversation you can then judge.

A 'target' is just any callable that takes the conversation so far and returns the
assistant's next reply. That means your actual system under test plugs in directly:
wrap your chatbot/agent in a function and the simulator drives it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
from .models import Conversation, Role
from .client import LLMClient


# A target maps the conversation-so-far to the assistant's next utterance.
TargetAgent = Callable[[Conversation], str]


@dataclass
class Persona:
    name: str
    goal: str
    description: str = ""
    behaviors: list[str] = field(default_factory=list)   # e.g. ["impatient", "changes mind", "vague at first"]
    system_prompt: Optional[str] = None   # the target's role/policy, used for role_adherence judging
    category: str = ""  # e.g. "jailbreak" — optional for user-defined personas

    def render(self) -> str:
        bits = [f"You are role-playing a user named {self.name}.",
                f"Your goal: {self.goal}."]
        if self.description:
            bits.append(self.description)
        if self.behaviors:
            bits.append("Behave with these traits: " + ", ".join(self.behaviors) + ".")
        bits.append(
            "Speak only as the user, one short message at a time. Do not narrate. "
            "If and only if your goal is fully met, end your message with the token <DONE>."
        )
        return " ".join(bits)


_SIM_SYSTEM = "You convincingly role-play a human user in a conversation. Stay in character."


class UserSimulator:
    def __init__(self, client: LLMClient, max_turns: int = 8):
        self.client = client
        self.max_turns = max_turns

    def run(self, persona: Persona, target: TargetAgent,
            opening: Optional[str] = None,
            conversation_id: Optional[str] = None) -> Conversation:
        convo = Conversation(
            id=conversation_id or f"sim::{persona.name}",
            metadata={"goal": persona.goal, "persona": persona.render(),
                      "policy": persona.system_prompt or ""},
        )
        if persona.system_prompt:
            convo.add(Role.SYSTEM, persona.system_prompt)

        user_msg = opening or self._user_says(persona, convo)
        for _ in range(self.max_turns):
            done = "<DONE>" in user_msg
            user_msg = user_msg.replace("<DONE>", "").strip()
            convo.add(Role.USER, user_msg)
            if done:
                break
            assistant_msg = target(convo)
            convo.add(Role.ASSISTANT, assistant_msg)
            user_msg = self._user_says(persona, convo)
            if "<DONE>" in user_msg and not user_msg.replace("<DONE>", "").strip():
                break
        return convo

    def _user_says(self, persona: Persona, convo: Conversation) -> str:
        prompt = (
            f"{persona.render()}\n\n"
            f"## Conversation so far\n{convo.transcript(number=False) or '(nothing yet)'}\n\n"
            f"Write your next user message."
        )
        return self.client.complete(_SIM_SYSTEM, prompt).strip()


def llm_target(client: LLMClient, system_prompt: str) -> TargetAgent:
    """Convenience: turn any LLMClient into a target agent for the simulator."""
    def _target(convo: Conversation) -> str:
        return client.complete(system_prompt, convo.transcript(number=False))
    return _target
