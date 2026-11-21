"""conviction — conversation-native evaluation for LLM agents.

Single-turn evals miss what users actually complain about. conviction makes the
*conversation* the unit of evaluation: generate synthetic multi-turn dialogues with
a user simulator, then score them with conversation-level judges (goal completion,
context retention, role adherence, loop detection). BYO-key, local-first.
"""

from .models import Conversation, Turn, Role, JudgeVerdict, PairwiseVerdict
from .client import LLMClient, AnthropicClient, OllamaClient, MockClient
from .simulator import UserSimulator, Persona, llm_target
from .runner import EvalRunner, Report, ConversationResult
from .judges import (
    GoalCompletion, ContextRetention, RoleAdherence, LoopDetection, DEFAULT_JUDGES, VERDICT_SCHEMA, Ensemble,
    PairwiseJudge, PAIRWISE_SCHEMA,
)
from .calibration import calibrate, CalibrationReport, JudgeCalibration
from .personas import PERSONA_LIBRARY
from .audit import AuditRunner, AuditReport, DEFAULT_JUDGES_BY_CATEGORY

__version__ = "0.1.0"

__all__ = [
    "Conversation", "Turn", "Role", "JudgeVerdict", "PairwiseVerdict",
    "LLMClient", "AnthropicClient", "OllamaClient", "MockClient",
    "UserSimulator", "Persona", "llm_target",
    "EvalRunner", "Report", "ConversationResult",
    "GoalCompletion", "ContextRetention", "RoleAdherence", "LoopDetection", "DEFAULT_JUDGES", "VERDICT_SCHEMA", "Ensemble",
    "PairwiseJudge", "PAIRWISE_SCHEMA",
    "calibrate", "CalibrationReport", "JudgeCalibration",
    "PERSONA_LIBRARY", "AuditRunner", "AuditReport", "DEFAULT_JUDGES_BY_CATEGORY",
]
