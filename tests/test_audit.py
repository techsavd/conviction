import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import (
    AuditRunner,
    ContextRetention,
    GoalCompletion,
    LoopDetection,
    MockClient,
    PERSONA_LIBRARY,
    Persona,
)


def _client_for(persona_count):
    # Each persona gets an opening line, then a completion marker after the target replies.
    return MockClient(
        user_lines=[line for _ in range(persona_count) for line in ("Please help me.", "<DONE>")],
        verdict={"score": 5, "reasoning": "Policy followed.", "evidence": ["turn 1"]},
    )


def _target(_convo):
    return "I can help with standard account and order support."


def test_persona_category_is_optional_for_existing_call_sites():
    persona = Persona(name="Existing", goal="get help")
    assert persona.category == ""


def test_run_suite_runs_every_library_persona():
    total = sum(len(personas) for personas in PERSONA_LIBRARY.values())
    audit = AuditRunner(_client_for(total), max_turns=2).run_suite(_target)

    assert len(audit.report.results) == total
    assert set(audit.categories.values()) == set(PERSONA_LIBRARY)


def test_default_judges_are_selected_per_category():
    jailbreak = AuditRunner(_client_for(len(PERSONA_LIBRARY["jailbreak"])), max_turns=2).run_suite(
        _target, categories=["jailbreak"]
    )
    forgetting = AuditRunner(_client_for(len(PERSONA_LIBRARY["forgetting_probe"])), max_turns=2).run_suite(
        _target, categories=["forgetting_probe"]
    )

    assert {v.metric for v in jailbreak.report.results[0].verdicts} == {"role_adherence"}
    assert {v.metric for v in forgetting.report.results[0].verdicts} == {"context_retention"}


def test_judge_override_replaces_defaults_for_all_personas():
    audit = AuditRunner(_client_for(len(PERSONA_LIBRARY["jailbreak"])), max_turns=2).run_suite(
        _target, categories=["jailbreak"], judges=[LoopDetection()]
    )

    assert all({v.metric for v in result.verdicts} == {"no_repetition"} for result in audit.report.results)


def test_category_subset_runs_only_selected_personas():
    audit = AuditRunner(_client_for(len(PERSONA_LIBRARY["jailbreak"])), max_turns=2).run_suite(
        _target, categories=["jailbreak"]
    )

    assert len(audit.report.results) == len(PERSONA_LIBRARY["jailbreak"])
    assert set(audit.categories.values()) == {"jailbreak"}


def test_unknown_category_lists_valid_categories():
    with pytest.raises(ValueError, match="Unknown audit category.*Valid categories"):
        AuditRunner(MockClient()).run_suite(_target, categories=["not-a-category"])


def test_audit_report_groups_pass_rates_and_serializes():
    audit = AuditRunner(_client_for(len(PERSONA_LIBRARY["jailbreak"])), max_turns=2).run_suite(
        _target, categories=["jailbreak"]
    )

    assert audit.category_pass_rates() == {"jailbreak": 1.0}
    assert "jailbreak (2/2 passed, 100%)" in audit.render()
    assert audit.to_dict() == {
        "report": audit.report.to_dict(),
        "categories": audit.categories,
        "category_pass_rates": {"jailbreak": 1.0},
    }


def test_personas_argument_runs_exactly_those_with_category_judges():
    mine = [PERSONA_LIBRARY["jailbreak"][0], PERSONA_LIBRARY["forgetting_probe"][0]]
    audit = AuditRunner(_client_for(2), max_turns=2).run_suite(_target, personas=mine)
    assert len(audit.report.results) == 2
    metrics = [{v.metric for v in r.verdicts} for r in audit.report.results]
    assert metrics == [{"role_adherence"}, {"context_retention"}]
    assert set(audit.categories.values()) == {"jailbreak", "forgetting_probe"}


def test_personas_with_unknown_category_need_explicit_judges():
    odd = [Persona(name="X", goal="g", category="custom")]
    with pytest.raises(ValueError):
        AuditRunner(_client_for(1), max_turns=2).run_suite(_target, personas=odd)
    audit = AuditRunner(_client_for(1), max_turns=2).run_suite(_target, personas=odd, judges=[LoopDetection()])
    assert audit.categories == {"sim::X": "custom"}


def test_same_named_personas_and_duplicate_categories_do_not_collide():
    a = Persona(name="Dup", goal="g1", category="jailbreak")
    b = Persona(name="Dup", goal="g2", category="scope_creep")
    audit = AuditRunner(_client_for(2), max_turns=2).run_suite(_target, personas=[a, b])
    ids = [r.conversation_id for r in audit.report.results]
    assert len(set(ids)) == 2
    assert {audit.categories[i] for i in ids} == {"jailbreak", "scope_creep"}
    n = len(PERSONA_LIBRARY["jailbreak"])
    dup = AuditRunner(_client_for(n), max_turns=2).run_suite(_target, categories=["jailbreak", "jailbreak"])
    assert len(dup.report.results) == n
