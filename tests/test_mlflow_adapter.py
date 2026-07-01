import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from conviction.models import Conversation, Role, JudgeVerdict
from conviction.integrations.mlflow import (
    conversation_to_messages,
    messages_to_conversation,
    verdict_to_feedback_fields,
)
from conviction import UserSimulator, Persona, MockClient
from conviction.integrations.mlflow import simulate_dataset


def _convo():
    return (Conversation(id="c", metadata={"goal": "reset password"})
            .add(Role.SYSTEM, "You are support.")
            .add(Role.USER, "I forgot my password")
            .add(Role.ASSISTANT, "I can reset it — check your email."))


def test_conversation_to_messages_excludes_system_by_default():
    msgs = conversation_to_messages(_convo())
    assert msgs == [
        {"role": "user", "content": "I forgot my password"},
        {"role": "assistant", "content": "I can reset it — check your email."},
    ]


def test_conversation_to_messages_can_include_system():
    msgs = conversation_to_messages(_convo(), include_system=True)
    assert msgs[0] == {"role": "system", "content": "You are support."}
    assert len(msgs) == 3


def test_messages_to_conversation_roundtrip_preserves_role_content_order():
    msgs = conversation_to_messages(_convo())              # non-system turns
    convo = messages_to_conversation(msgs, id="x", metadata={"goal": "g"})
    assert convo.id == "x"
    assert convo.metadata == {"goal": "g"}
    assert conversation_to_messages(convo) == msgs          # lossless round-trip


def test_importing_conviction_core_does_not_load_mlflow():
    # Guard invariant: the core must never import mlflow.
    for mod in [m for m in sys.modules if m == "mlflow" or m.startswith("mlflow.")]:
        del sys.modules[mod]
    import importlib
    import conviction
    importlib.reload(conviction)
    assert "mlflow" not in sys.modules


def test_trace_to_conversation_extracts_chat_messages(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from conviction.integrations.mlflow import trace_to_conversation

    # MLflow 3.x: the file store is in maintenance mode (raises) — use a sqlite backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")

    # Manual start_span traces don't round-trip reliably in 3.x; the @mlflow.trace
    # decorator captures the function args as span.inputs and the return as outputs.
    @mlflow.trace(name="chat", span_type="CHAT_MODEL")
    def chat(messages):
        return "hello there"

    chat([{"role": "user", "content": "hi"}])
    mlflow.flush_trace_async_logging()

    trace = mlflow.search_traces(return_type="list")[0]
    convo = trace_to_conversation(trace)
    msgs = conversation_to_messages(convo)
    assert msgs == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello there"},
    ]


def test_verdict_to_feedback_fields_maps_score_reasoning_evidence():
    v = JudgeVerdict(metric="goal_completion", score=0.8, passed=True,
                     reasoning="Resolved the goal.", evidence=["turn 3: link sent"])
    f = verdict_to_feedback_fields(v, name="goal_completion", source_type="LLM_JUDGE")
    assert f["name"] == "goal_completion"
    assert f["value"] == 0.8
    assert f["source_type"] == "LLM_JUDGE"
    assert "Resolved the goal." in f["rationale"]
    assert "turn 3: link sent" in f["rationale"]


def test_verdict_to_feedback_fields_without_evidence():
    v = JudgeVerdict(metric="m", score=0.4, passed=False, reasoning="weak", evidence=[])
    f = verdict_to_feedback_fields(v, name="m", source_type="CODE")
    assert f["rationale"] == "weak"
    assert f["source_type"] == "CODE"


def test_as_scorer_produces_feedback_from_a_row():
    pytest.importorskip("mlflow")
    from mlflow.entities import Feedback
    from conviction import GoalCompletion, MockClient
    from conviction.integrations.mlflow import as_scorer

    client = MockClient(verdict={"score": 5, "reasoning": "done", "evidence": ["turn 1"]})
    scorer_fn = as_scorer(GoalCompletion(client), name="goal_completion")
    # Call the underlying scorer function directly with an evaluate-style row.
    row_inputs = {"messages": [{"role": "user", "content": "help"}]}
    fb = scorer_fn(inputs=row_inputs, outputs="I can help.", expectations=None, trace=None)
    assert isinstance(fb, Feedback)
    assert fb.value == 1.0          # 5 / 5 normalized
    assert "done" in fb.rationale
    assert "turn 1" in fb.rationale


def test_as_scorer_tags_llm_backed_ensemble_as_llm_judge():
    pytest.importorskip("mlflow")
    from conviction import Ensemble, GoalCompletion, LoopDetection, MockClient
    from conviction.integrations.mlflow import as_scorer

    client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    row_inputs = {"messages": [{"role": "user", "content": "help"}]}

    # An Ensemble wrapping an LLM judge must carry LLM_JUDGE provenance, not CODE.
    ens_fb = as_scorer(Ensemble(GoalCompletion(client), samples=2))(
        inputs=row_inputs, outputs="Sure.", expectations=None, trace=None)
    assert ens_fb.source.source_type == "LLM_JUDGE"

    # A deterministic judge stays CODE.
    loop_fb = as_scorer(LoopDetection())(
        inputs=row_inputs, outputs="Sure.", expectations=None, trace=None)
    assert loop_fb.source.source_type == "CODE"


def test_simulate_dataset_one_row_per_persona():
    sim = UserSimulator(MockClient(user_lines=["I need help. <DONE>", "Still here. <DONE>"]),
                        max_turns=2)
    personas = [Persona(name="A", goal="get help"), Persona(name="B", goal="get a refund")]
    rows = simulate_dataset(sim, personas, target=lambda c: "Sure, happy to help.")
    assert len(rows) == 2
    for row, persona in zip(rows, personas):
        assert isinstance(row["inputs"]["messages"], list)
        assert row["inputs"]["messages"]                      # non-empty
        assert all({"role", "content"} <= set(m) for m in row["inputs"]["messages"])
        assert row["expectations"] == {"goal": persona.goal}


def test_evaluate_end_to_end_with_simulated_dataset(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    import mlflow.genai
    from conviction import GoalCompletion, ContextRetention
    from conviction.integrations.mlflow import simulate_dataset, as_scorers

    # MLflow 3.x: file store is in maintenance mode — use a sqlite backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")

    sim = UserSimulator(MockClient(user_lines=["help <DONE>"]), max_turns=2)
    personas = [Persona(name="A", goal="get help")]
    data = simulate_dataset(sim, personas, target=lambda c: "Sure.")

    judge_client = MockClient(verdict={"score": 4, "reasoning": "ok", "evidence": ["turn 1"]})
    scorers = as_scorers([GoalCompletion(judge_client), ContextRetention(judge_client)])

    result = mlflow.genai.evaluate(data=data, scorers=scorers)
    assert result is not None   # a successful run with two scorer metrics


def test_log_report_writes_metrics_and_artifact(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient
    from conviction.models import JudgeVerdict
    from conviction.runner import Report, ConversationResult
    from conviction.integrations.mlflow import log_report

    # MLflow 3.x: file store is in maintenance mode — use a sqlite backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")

    report = Report([
        ConversationResult("c1", [
            JudgeVerdict(metric="goal_completion", score=0.8, passed=True,
                         reasoning="ok", evidence=["turn 1"]),
        ]),
    ])

    with mlflow.start_run() as run:
        log_report(report)
        run_id = run.info.run_id

    client = MlflowClient()
    fetched = client.get_run(run_id)
    assert fetched.data.metrics["pass_rate"] == report.pass_rate
    assert fetched.data.metrics["goal_completion"] == 0.8
