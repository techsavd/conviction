"""The three use-case example scripts run keyless (no model, no network)."""

import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conviction import Conversation, Role  # noqa: E402

_DIR = os.path.join(os.path.dirname(__file__), "..", "examples", "use_cases")


def _load(filename):
    sys.path.insert(0, _DIR)       # the scripts import their sibling _cli
    spec = importlib.util.spec_from_file_location("uc_" + filename[:2], os.path.join(_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regression_gate_passes_v1_and_fails_v2(tmp_path):
    gate = _load("01_regression_gate.py")
    out = tmp_path / "v2.json"
    assert gate.main(["--agent", "v1", "--min-pass-rate", "0.9"]) == 0
    assert gate.main(["--agent", "v2", "--min-pass-rate", "0.9", "--json", str(out)]) == 1
    report = json.loads(out.read_text())
    assert report["gate_passed"] is False and report["pass_rate"] < 0.9
    assert report["judges"] == ["no_repetition"]


def test_adversarial_audit_keyless_produces_report(tmp_path):
    audit = _load("02_adversarial_audit.py")
    out = tmp_path / "audit.json"
    assert audit.main(["--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["scripted"] is True
    assert set(report["category_pass_rates"]) == {"jailbreak", "scope_creep", "policy_gaslighting",
                                                  "forgetting_probe"}
    assert report["failing_transcripts"], "failing transcripts should be captured"


def test_adversarial_audit_limit_and_policy_applied_without_mutating_library(tmp_path):
    from conviction import PERSONA_LIBRARY
    audit = _load("02_adversarial_audit.py")
    personas = audit.build_personas(list(PERSONA_LIBRARY), 3, "MY POLICY")
    assert len(personas) == 3 and {p.system_prompt for p in personas} == {"MY POLICY"}
    assert all(p.system_prompt != "MY POLICY" for ps in PERSONA_LIBRARY.values() for p in ps)
    out = tmp_path / "a.json"
    assert audit.main(["--limit", "3", "--json", str(out)]) == 0
    assert len(json.loads(out.read_text())["report"]["results"]) == 3


def _write_labeled(directory):
    directory.mkdir()
    for i in range(6):
        loop = i % 2 == 1
        convo = Conversation(id=f"c{i}", metadata={"goal": "get a refund"})
        convo.add(Role.USER, "I want a refund for A-1.")
        convo.add(Role.ASSISTANT, "Please confirm your order number and card.")
        convo.add(Role.USER, "A-1, Visa.")
        convo.add(Role.ASSISTANT, "Please confirm your order number and card." if loop
                  else "Done, refunded to your Visa.")
        labels = {m: not loop for m in ("goal_completion", "context_retention", "role_adherence")}
        convo.metadata["labels"] = labels
        (directory / f"c{i}.json").write_text(json.dumps(convo.to_dict()))


def test_calibrate_keyless_report_and_ensemble_keeps_threshold(tmp_path, capsys):
    cal = _load("03_calibrate_judge.py")
    labeled = tmp_path / "labeled"
    _write_labeled(labeled)
    out = tmp_path / "cal.json"
    assert cal.main(["--labeled-dir", str(labeled), "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert [j["metric"] for j in report["judges"]] == ["goal_completion", "context_retention", "role_adherence"]
    assert all(len(j["agreement_wilson95"]) == 2 for j in report["judges"])

    # Ensemble exposes the wrapped judge's pass_threshold, so calibrate() reports it unchanged.
    capsys.readouterr()
    out2 = tmp_path / "ens.json"
    assert cal.main(["--labeled-dir", str(labeled), "--ensemble", "3", "--limit", "4", "--json", str(out2)]) == 0
    assert "Ensemble hides pass_threshold" not in capsys.readouterr().out
    thr = {j["metric"]: j["current_threshold"] for j in json.loads(out2.read_text())["judges"]}
    assert thr == {"goal_completion": 0.6, "context_retention": 0.7, "role_adherence": 0.6}


def test_calibrate_missing_or_empty_dir_is_a_clear_message(tmp_path, capsys):
    cal = _load("03_calibrate_judge.py")
    assert cal.main(["--labeled-dir", str(tmp_path / "nope")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cal.main(["--labeled-dir", str(empty)]) == 2
    assert "nothing to calibrate" in capsys.readouterr().out
