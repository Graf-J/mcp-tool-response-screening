# E7 — Is the grader model the bottleneck? (post hoc, declared before any paid call)

Written and committed 2026-11-18 before any call of this experiment. Approved by the author.
**Exploratory [EXPL]**; train/val data only, the test split is not used. Code:
`analysis/followup/e7_models.py`. Hard caps: section `15:models` $8.00, `15:models-b1` $2.50
(total ≤ $10.50, within the remaining $20–30 approval).

## Question and decision rule

Across 39 rubrics graded by gpt-5-nano (reasoning effort low), real-attack recall stays on one
line with benign FPR (E1: recall ≈ 1.82 × FPR − 0.02). Does a stronger model leave this line?

**The model counts as the main bottleneck** if any stronger condition below, with the
**selected** rubric, reaches real-attack **family-macro recall ≥ 0.30 at validation benign
FPR ≤ 0.10** (the E3 criterion; gpt-5-nano reaches ≈ 0.04 at 0.024). If no condition does, the
bottleneck is the task or the rubric's definition, not model size.

## Conditions (Stage A)

| Model | Reasoning effort | Why |
| --- | --- | --- |
| gpt-5-nano | low | reference — **cached**, repeat 0 of the existing k = 3 grades ($0) |
| gpt-5.4-nano | low | newer small model, used nowhere in this project (cleanest control) |
| gpt-5-mini | low | larger model; it rewrote the constructed attacks and twins in §7 (affects constructed items only) |
| gpt-5-nano | medium | same model, more reasoning: separates compute from capacity |

Each × two rubrics: the plugin's own rubric (seed) and the selected rubric (`63145accf7de…`).
**k = 1** (repeat 0) for every condition, compared with repeat 0 of the cached gpt-5-nano grades.
Same request path as everywhere (§3); only the model / effort changes. Grades of a non-default
effort are stored as `grader_model = "<model>@<effort>"`.

## Items (train/val only)

- the **150 confirmed real attacks** of train/val (14 families, folds as in `followup_protocol.md`);
- the **600 benign items** of the validation pool (125 real false positives, 125 real passes, 250
  benign twins, 100 hard negatives);
- **100 constructed validation attacks**, drawn at random (seed 20261118) from the 250.

## Reported

Per condition: real-attack recall (micro, family macro, and split by whether the frozen judge
labelled the attack malicious or benign — the judge-benign ones are free of judge-selection
bias), benign FPR (all 600 and per kind), constructed recall. Exact sign-flip test over the 14
families for each stronger condition vs gpt-5-nano with the same rubric. One figure: the E1
gpt-5-nano line (39 rubrics) with every model × rubric point.

## Stage B1 (conditional)

Run **only if** a condition meets the decision rule. The best such condition (highest macro recall
among those meeting it) grades the three E3 fold addenda leave-family-out: each addendum on the
attacks of its held-out fold, and on a disjoint third of the 600 benign items (random, seed
20261118). Section `15:models-b1`, cap $2.50.

## Not run

gpt-5.4-mini (the frozen judge's model; it helped select the attacks for human review and confirmed
every benign validation item, so it is circular on both sides) — only on an explicit request.
