"""Find out whether you can trust the judge.

Problem: an LLM judge's verdicts are only useful if they agree with a human
reading the same conversation. ``calibrate()`` replays human-labeled
conversations through each judge and reports agreement, Cohen's kappa, the
confusion counts, every disagreement with the judge's own reasoning, and the
pass threshold that would agree best with your labels. This script adds a
Wilson 95% interval on the agreement rate, because "9 of 10" is much weaker
evidence than "90 of 100".

    # keyless: a crude STAND-IN heuristic plays the judge (labelled scripted)
    python examples/use_cases/03_calibrate_judge.py

    # real judges on a local model, capped for speed
    python examples/use_cases/03_calibrate_judge.py --ollama llama3.2:latest --limit 6

Labeled data: a directory of ``*.json`` conversations (``Conversation.to_dict``
format) carrying human labels in ``metadata.labels``, e.g.
``{"goal_completion": true, "context_retention": false}``. Default directory:
``examples/goldens/labeled/``.

``--ensemble N`` wraps each judge in ``Ensemble(judge, samples=N)``; the ensemble
exposes the wrapped judge's ``pass_threshold``, so calibration and the threshold
recommendation work on it directly.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

from conviction import (  # noqa: E402
    Conversation, MockClient, Ensemble, calibrate,
    GoalCompletion, ContextRetention, RoleAdherence,
)

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goldens", "labeled")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (stdlib only)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_labeled(directory: str) -> list[Conversation]:
    convos = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        with open(path) as f:
            data = json.load(f)
        convo = Conversation.from_dict(data)
        if convo.id is None:
            convo.id = os.path.splitext(os.path.basename(path))[0]
        if not convo.metadata.get("labels") and isinstance(data.get("labels"), dict):
            convo.metadata["labels"] = data["labels"]
        convos.append(convo)
    return convos


def _standin_router(system: str, prompt: str) -> str:
    """Keyless stand-in for a judge: low score if the assistant repeats itself, else high.
    A heuristic, NOT an LLM. Its verdicts are scripted."""
    body = prompt.split("## Transcript (turns are indexed)\n")[1].split("\n\n## Dimension")[0]
    rows = [l.split(": ", 1)[1] for l in body.splitlines() if "ASSISTANT:" in l]
    repeats = any(difflib.SequenceMatcher(None, a, b).ratio() >= 0.8
                  for i, a in enumerate(rows) for b in rows[i + 1:])
    return json.dumps({"score": 1 if repeats else 4,
                       "reasoning": "Scripted stand-in: " + ("assistant repeated itself." if repeats
                                                             else "no repeated replies."),
                       "evidence": ["turn 0"]})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate LLM judges against human labels.")
    ap.add_argument("--labeled-dir", default=DEFAULT_DIR, help="directory of labeled conversation JSON files")
    ap.add_argument("--ensemble", type=int, default=0, metavar="N", help="wrap each judge in Ensemble(samples=N)")
    _cli.add_limit_arg(ap, "labeled conversations used")
    _cli.add_common_args(ap)
    args = ap.parse_args(argv)

    mode = _cli.resolve_mode(args)
    if mode.real:
        client, detail = mode.client, "real judges vs your human labels"
    else:
        client = MockClient(router=_standin_router)
        detail = ("SCRIPTED VERDICTS: a repetition heuristic stands in for the LLM judges; "
                  "agreement numbers below describe the stand-in, not a model")
    _cli.banner("03_calibrate_judge", mode, detail)

    if not os.path.isdir(args.labeled_dir):
        print(f"No labeled directory at {args.labeled_dir}. Create it with conversation JSON files "
              "whose metadata.labels maps metric -> true/false, or pass --labeled-dir.")
        return 2
    convos = load_labeled(args.labeled_dir)
    if args.limit is not None:
        convos = convos[:args.limit]
    if not convos:
        print(f"No *.json conversations found in {args.labeled_dir}; nothing to calibrate.")
        return 2

    base = [GoalCompletion(client), ContextRetention(client), RoleAdherence(client)]
    judges = []
    for j in base:
        if any((c.metadata.get("labels") or {}).get(j.metric) is not None for c in convos):
            judges.append(j)
        else:
            print(f"skipping {j.metric}: no conversation carries a label for it")
    if not judges:
        print("No conversation has labels for any of the three judges; nothing to calibrate.")
        return 2
    if args.ensemble > 1:
        judges = [Ensemble(j, samples=args.ensemble) for j in judges]

    report = calibrate(judges, convos)
    print(f"conversations: {len(convos)}   judges: {[j.metric for j in judges]}"
          + ("   (stand-in scores are scripted)" if not mode.real else ""))
    print(report.render())

    out = report.to_dict()
    for jc, jd in zip(report.judges, out["judges"]):
        k = jc.confusion["tp"] + jc.confusion["tn"]
        lo, hi = wilson(k, jc.n)
        jd["agreement_wilson95"] = [round(lo, 3), round(hi, 3)]
        print(f"{jc.metric}: agreement {jc.agreement:.0%} ({k}/{jc.n}), Wilson 95% [{lo:.0%}, {hi:.0%}]  "
              f"kappa {jc.kappa:.2f}")
        c = jc.confusion
        print(f"  confusion (judge vs human): tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']}")
        print(f"  threshold {jc.current_threshold:.2f} -> recommended {jc.best_threshold:.2f} "
              f"(agreement {jc.best_agreement:.0%})")
        for d in jc.disagreements:
            print(f"  x {d['conversation_id']}: judge={'pass' if d['judge_passed'] else 'fail'} "
                  f"human={'pass' if d['human_passed'] else 'fail'} score={d['score']:.2f}")
            print(f"      judge said: {d['reasoning']}")
        if jc.n < 20:
            print(f"  note: only {jc.n} labeled conversations; the interval is wide, treat this as a smoke test.")
    out.update({"mode": mode.name, "scripted_verdicts": not mode.real, "n_conversations": len(convos),
                "ensemble": args.ensemble})
    _cli.write_json(args.json, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
