# E9 — Prompt × model: which works, prompt optimization, a larger model, or both? (post hoc, declared before any paid call)

Written and committed 2026-11-19 before any call of this experiment. Approved by the author.
**Exploratory [EXPL]. Declared third use of the test split; nothing is selected or changed from it.**
Code: `analysis/followup/e9_factorial.py`. Hard caps: `17:factorial` (grading) $7.00,
`17:factorial-judge` $1.00 — total ≤ $8.00 (remaining approval: ≈ $8.50).

## Design

A 2 × 3 grid, graders **gpt-5-nano** and **gpt-5-mini** (both reasoning effort low) × prompts:

| Prompt level | Rubric |
| --- | --- |
| P0 original | the plugin's own rubric (seed) |
| P1 optimized | the GEPA-selected rubric `63145accf7de…` (optimized for gpt-5-nano) |
| P2 optimized + intent criteria | P1 with E8's intent addendum (written by the reflection model from real attacks of all 14 train/val families; `e8_state.json`) |

**Test split** (exactly the E8 items: the 33-item attack set graded at k = 3 — 21 attacks known at the
time plus the 12 Queue A items, of which 6 are now labelled malicious — 3,000 random real responses
and 350 constructed items at k = 1). Four cells exist (§11.3, E8). **New cells:** gpt-5-mini × P0 and
gpt-5-nano × P2, graded on the same items with the same k. New flags among the 3,000 without a frozen-
judge label are judged.

**Train/val** (existing, no new calls): gpt-5-nano × P0/P1 and gpt-5-mini × P0/P1 (E7 items, repeat 0);
P2 leave-family-out: gpt-5-nano from E3, gpt-5-mini from E7 Stage B1 (each attack scored by the
addendum that never saw its family; FPR averaged over the three addenda).

## Measures (as in E8 / E7)

- Test: recall on real attacks (primary: the 4 rubric-decided families of the original 21; also the
  27 attacks after Queue A, micro and rubric-family macro); FPR on the 3,000 random real responses
  (neither known attack nor judge-malicious); MSB, AgentDojo/InjecAgent recall; twin FPR.
- Train/val: family-macro and micro recall on the 150 real attacks; FPR on the 600 benign items.
- Effects with paired 95% CIs (server-level bootstrap, B = 2,000, attacks and random responses
  resampled jointly): model effect at each prompt level (mini − nano), prompt effect at each model
  (P1 − P0, P2 − P0), interaction (P2 − P0 under mini) − (P2 − P0 under nano), for recall and FPR.

## Decision rule for the paper's claim (fixed now)

A cell is a **usable operating point** if it meets the E8 criterion on the test split: primary
real-attack recall ≥ 0.30 **and** FPR on random real traffic ≤ 2%. (Train/val analogue, reported
alongside: macro ≥ 0.30 at benign FPR ≤ 10%.)

The claim **"neither prompt optimization nor a larger model alone suffices; the combination does"** is
supported on the test split if all three hold:

1. **No gpt-5-nano cell is usable** (P0, P1 or P2) — prompt work alone does not reach a usable point.
2. **gpt-5-mini × P0 is not usable** — a larger model alone does not.
3. **At least one of gpt-5-mini × P1 / P2 is usable** — the combination does.

If any condition fails, the paper reports what the grid shows instead.
