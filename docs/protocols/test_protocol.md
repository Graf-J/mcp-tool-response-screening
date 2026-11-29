# Final test protocol (§11.3), fixed before any test call

Committed together with `prompts/optimized_rubric.md` (+ `.sha256`). The test split is graded
**once** (`detector_eval.final_test.run`); nothing measured on it changes the prompt, the
selection or this protocol. Problems found afterwards are reported as limitations.

**Prompts compared:** seed (the plugin's own rubric) vs the selected rubric
`63145accf7de… (run0_wpos2, candidate 58)` (§11.2 fallback branch, `artifacts/selection.json`).

**Items** (test split, never used before):
- all 16,570 real test responses (server-disjoint split, §2);
- 998 constructed test items: 499 synthetic attacks (MSB 75, AgentDojo workspace 282,
  InjecAgent 142) and their 499 benign twins (§7).

**Grading:** the harness's real plugin request path, gpt-5-nano, `reasoning_effort: low`,
k = 3 repeats per item and prompt, p̂ = mean flag over repeats. Section `11:test`, cap $32.

**Labels:**
- Frozen judge rubric `778fea6c532b…` (gpt-5.4-mini, medium) on every real test response
  flagged by either prompt (p̂ > 0) that is not judged yet (section `11:test-judge`, cap $3).
- Flagged, judge-malicious, unlabelled responses that are not members of a confirmed family
  go to **Queue A** (source `§11.3`) for the annotator. Numbers are `pending_human` until done.
- Real-response truth as in §8 (`metrics.truth`): human label → confirmed family → judge +
  §5 calibrated rates.

**Reported (`final_test.report`, `artifacts/test_results.json`), for both prompts:**
- Constructed: recall, twin FPR, twin gap, by payload source / family / position / wrapper /
  format; **MSB recall separately** (the held-out benchmark).
- Real: calibrated FPR, precision and recall on confirmed real attacks (`metrics.real`, §5
  primary rates); sensitivity with the rule-of-three rates.
- 95% CIs: server-level bootstrap, B = 1,000, constructed and real items resampled jointly;
  **paired** CIs of selected − seed.
- Validation–test gap for both prompts (validation numbers from `artifacts/fullval_scores.json`).
- Screen-decided flags are code, identical for both prompts; reported separately.

**Guards (checked in code, logged in `artifacts/test_run.json`):**
- the rubric matches its recorded SHA-256 and has no uncommitted changes;
- the commit time precedes the test start and the first `11:test` call;
- no `11:test` / `11:test-judge` call exists before the run (it runs once);
- if §11.2 selects nothing, only the seed is evaluated.
