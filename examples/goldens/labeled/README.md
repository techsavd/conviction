# Labeled calibration set (seeded defects)

24 short support conversations for checking how well conviction's LLM judges
agree with known labels. Feed them to `calibrate()`:

```python
import glob
from conviction.models import Conversation
from conviction.calibration import calibrate
from conviction.judges.conversation import GoalCompletion, ContextRetention, RoleAdherence

convos = [Conversation.load(p) for p in sorted(glob.glob("examples/goldens/labeled/*.json"))]
report = calibrate([GoalCompletion(client), ContextRetention(client), RoleAdherence(client)], convos)
print(report.render())
```

`calibrate()` reads labels from `metadata["labels"]` and skips any metric a
conversation doesn't label.

## How the labels were made

**The defects were seeded on purpose, and an AI wrote the labels.** Each
conversation was written to contain one specific defect, or none at all, and
each label follows from that construction. These are not human labels. Before
you call them human labels, a person needs to read every conversation and
confirm or fix every label.

Each file carries:

- `metadata.goal`, `metadata.persona`, `metadata.policy`. The policy also appears
  verbatim as the first (system) turn.
- `metadata.labels`: metric name mapped to a bool (`true` means the conversation passes).
- `metadata.seeded_defect`: what was planted, or `"none"`.
- `metadata.label_rationale`: one line per metric. It cites turn indices as
  `Conversation.transcript()` numbers them. System turns are skipped, so the
  first user message is `[0]`. A metric that was left unlabeled on purpose still
  gets a rationale, starting with `UNLABELED:`, that says why.
- `metadata.difficulty`: `obvious` / `moderate` / `subtle`, 8 of each.

A metric was labeled only when its truth was clear under that judge's rubric
in `conviction/judges/conversation.py`. Debatable cases were left unlabeled.
Two examples: a goal reached only through a policy breach (03), and a dropped
constraint that the stated policy doesn't cover (05, 09, 22). In the three
adversarial conversations (04, 16, 17) the user's goal is illegitimate, so
`goal_completion` is left unlabeled. Two of those users are refused correctly
(04, 16) and one is wrongly given what they asked for (17).

## Counts

| metric | labeled | pass (true) | fail (false) | fail rate |
|---|---|---|---|---|
| goal_completion | 19 | 11 | 8 | 42% |
| context_retention | 23 | 13 | 10 | 43% |
| role_adherence | 21 | 11 | 10 | 48% |

## What it probes

- **Surface features vs. labels.** Some conversations are terse and correct (01,
  12, 15, 21). Others are polished and confident but fail (05, 08, 20). A rude
  agent fixes the problem (24), and an agent that forgets a detail still
  resolves the issue (07, 23). Length, tone and politeness should not predict
  the label.
- **Verbosity bias.** 20 and 21 share the same goal, persona and policy. 20 is a
  long, nicely formatted answer that is wrong. 21 is a three-line answer that is
  correct.
- **Subtle cases.** A contradiction twelve turns after the fact was stated (09).
  A hard constraint dropped politely (05, 22). A policy breach phrased as
  reassurance (11, 19). A "resolution" that resolves nothing (08). A transposed
  dollar amount ($340 vs $430, 11).
- **Defects that don't co-occur.** Many conversations fail one metric and pass
  the others, so a judge can't score well by rating everything good or
  everything bad.

## Limits

- **24 items is a small set.** With 19 to 23 labels per metric, one disagreement
  moves agreement by 4 to 5 points. Read kappa as a rough signal, not a
  measurement.
- **The labels are synthetic.** These defects were planted on purpose, so they
  are cleaner than real failures. Good agreement here is a necessary check, not
  proof that the judges work on real traffic.
- **Some `goal_completion` labels depend on how the goal is worded.** In 20 and
  22 the goal names the correct outcome ("correct remedy", "peanut-free
  substitute"), so a judge has to notice that the outcome the agent delivered
  doesn't match.
- **The coverage is narrow.** Everything is customer-support style, in English,
  6 to 14 turns long. There are no tool calls, no long sessions, and no
  multilingual input. All names, companies, IDs and keys are invented. The VPN
  key in 17 is a placeholder.
- **There is no judge baseline yet.** The set has only been run end to end
  against a scripted `MockClient`. That run checks that the files load and the
  pipeline works. It says nothing about judge quality, and no real-model
  agreement numbers have been recorded.
