"""MLflow interop for conviction (optional — requires `pip install conviction[mlflow]`).

This module is NEVER imported by conviction's core. `mlflow` is imported lazily inside
the functions that touch it, so the pure conversion helpers here import and run with
only the stdlib installed.
"""

from __future__ import annotations

from ..models import Conversation, Role


def conversation_to_messages(convo: Conversation, include_system: bool = False) -> list[dict]:
    """Render a Conversation as MLflow chat messages: [{"role", "content"}, ...]."""
    out = []
    for t in convo.turns:
        if t.role == Role.SYSTEM and not include_system:
            continue
        out.append({"role": t.role.value, "content": t.content})
    return out


def messages_to_conversation(messages: list[dict], *, id: str | None = None,
                             metadata: dict | None = None) -> Conversation:
    """Inverse of conversation_to_messages. Unknown roles raise via Role(<str>)."""
    convo = Conversation(id=id, metadata=dict(metadata or {}))
    for m in messages:
        convo.add(Role(m["role"]), m.get("content", ""))
    return convo


def _output_text(outputs) -> str:
    """Best-effort extraction of assistant text from a span's outputs."""
    if outputs is None:
        return ""
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, dict):
        if isinstance(outputs.get("content"), str):
            return outputs["content"]
        # OpenAI-style chat completion shape
        choices = outputs.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            if isinstance(msg.get("content"), str):
                return msg["content"]
    return str(outputs)


def trace_to_conversation(trace, *, id: str | None = None,
                          metadata: dict | None = None) -> Conversation:
    """Reconstruct a Conversation from an MLflow Trace.

    Walks `trace.data.spans` for the last span whose `inputs` carries a `messages`
    list (a chat/LLM span), uses those as the conversation, and appends the span's
    `outputs` as a final assistant turn. Raises ValueError if no chat messages found.
    """
    import mlflow  # noqa: F401  (the trace is an mlflow entity; ensures the dep is present)

    spans = list(getattr(trace.data, "spans", None) or [])
    messages = None
    final_output = None
    for span in spans:
        ins = getattr(span, "inputs", None)
        if isinstance(ins, dict) and isinstance(ins.get("messages"), list):
            messages = ins["messages"]
            final_output = getattr(span, "outputs", None)
    if messages is None:
        raise ValueError("trace contains no chat messages to convert")
    convo = messages_to_conversation(messages, id=id, metadata=metadata or {})
    text = _output_text(final_output)
    if text:
        convo.add(Role.ASSISTANT, text)
    return convo


def verdict_to_feedback_fields(verdict, name: str, source_type: str) -> dict:
    """Pure mapping from a JudgeVerdict to the fields an MLflow Feedback needs."""
    rationale = verdict.reasoning
    if verdict.evidence:
        rationale = rationale + "\n\nEvidence:\n- " + "\n- ".join(verdict.evidence)
    return {
        "name": name,
        "value": verdict.score,
        "rationale": rationale,
        "source_type": source_type,
    }


def _conversation_from_row(inputs, outputs, trace) -> Conversation:
    """Rebuild the Conversation a judge should score from an MLflow evaluate row."""
    if trace is not None:
        return trace_to_conversation(trace)
    messages = (inputs or {}).get("messages", []) if isinstance(inputs, dict) else []
    convo = messages_to_conversation(messages)
    text = _output_text(outputs)
    if text:
        convo.add(Role.ASSISTANT, text)
    return convo


def as_scorer(judge, name: str | None = None):
    """Wrap a conviction judge as an MLflow @scorer-decorated callable.

    The judge may be any object exposing `.judge(convo) -> JudgeVerdict` (the concrete
    conversation judges or an Ensemble). Deterministic judges (no `client`) are tagged
    source CODE; LLM-backed judges are tagged LLM_JUDGE.
    """
    from mlflow.genai.scorers import scorer
    from mlflow.entities import Feedback, AssessmentSource

    metric = name or getattr(judge, "metric", "conviction_judge")
    # Ensemble wraps its judge as .judge_impl; unwrap so an LLM-backed ensemble
    # is tagged LLM_JUDGE rather than CODE.
    inner = getattr(judge, "judge_impl", judge)
    source_type = "CODE" if getattr(inner, "client", None) is None else "LLM_JUDGE"
    source_id = type(judge).__name__

    @scorer(name=metric)
    def _conviction_scorer(*, inputs=None, outputs=None, expectations=None, trace=None):
        convo = _conversation_from_row(inputs, outputs, trace)
        verdict = judge.judge(convo)
        fields = verdict_to_feedback_fields(verdict, metric, source_type)
        return Feedback(
            name=fields["name"],
            value=fields["value"],
            rationale=fields["rationale"],
            source=AssessmentSource(source_type=fields["source_type"], source_id=source_id),
        )

    return _conviction_scorer


def as_scorers(judges: list, names: list[str] | None = None) -> list:
    """Convenience: wrap a list of judges as MLflow scorers."""
    names = names or [None] * len(judges)
    return [as_scorer(j, n) for j, n in zip(judges, names)]


def simulate_dataset(simulator, personas: list, target, opening: str | None = None) -> list[dict]:
    """Run the UserSimulator per persona and return MLflow evaluate() `data` rows.

    Each row carries the synthesized conversation as MLflow chat `inputs` and the
    persona goal as `expectations`. Pure orchestration over the existing simulator —
    no MLflow import required to build the rows.
    """
    rows = []
    for persona in personas:
        convo = simulator.run(persona, target=target, opening=opening)
        rows.append({
            "inputs": {"messages": conversation_to_messages(convo)},
            "expectations": {"goal": persona.goal},
        })
    return rows


def log_report(report, run_id: str | None = None) -> None:
    """Log a conviction Report to MLflow: pass_rate + per-metric means as metrics,
    and the full report.to_dict() as a JSON artifact. Logs to the given run if
    `run_id` is provided, else to the active run."""
    import mlflow

    def _emit() -> None:
        mlflow.log_metric("pass_rate", report.pass_rate)
        for metric, mean in report.metric_means().items():
            mlflow.log_metric(metric, mean)
        mlflow.log_dict(report.to_dict(), "conviction_report.json")

    if run_id is not None:
        with mlflow.start_run(run_id=run_id):
            _emit()
    else:
        _emit()
